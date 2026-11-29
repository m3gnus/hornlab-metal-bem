import Foundation
import Metal

// Native Burton–Miller assembly for exterior prescribed-Neumann solves.
//
// The GPU assembles every regular (test, source, image) triangle pair in
// float32 with the six-point rule and skips the pairs listed here. Those
// singular and near pairs are integrated completely in float64 on the CPU and
// added to the float32 system afterwards, so there is no regular-minus-
// correction cancellation however thin a wall is.
//
// Singular pairs (a shared vertex, edge or face) use Duffy rules whose order
// follows the pair's closeness; slivers and close caps use the adaptive path.
// The adaptive path (near pairs and those singular pairs) takes the source
// integral at each test point in polar coordinates about the projection of
// the point, with sinh-transformed Gauss rules along each fan edge and each
// ray, and grades the test face anisotropically towards the source edges and
// the line where the test plane cuts the source. Cost grows with the log of
// size over gap, so thin walls and long slivers stay cheap. The only refused
// geometry is faces that touch, intersect or coincide without sharing a
// vertex.

private typealias V3 = SIMD3<Double>
private typealias V4 = SIMD4<Double>

@inline(__always) private func dot3(_ a: V3, _ b: V3) -> Double {
    a.x*b.x + a.y*b.y + a.z*b.z
}

@inline(__always) private func cross3(_ a: V3, _ b: V3) -> V3 {
    V3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)
}

@inline(__always) private func norm3(_ a: V3) -> Double {
    dot3(a, a).squareRoot()
}

// MARK: - Quadrature settings

// Sendable: the order table is written once, before any use, and never again.
private struct BMQuadratureSettings: @unchecked Sendable {
    // ln(1/tolerance) for the Gauss order estimate below.
    let logTolerance: Double
    // orderRatio[n] is the smallest panel ratio at which order n meets the
    // tolerance (see bmOrder): a table, so the hot loops take no logarithm.
    // Built once for the standard settings; nil for a loosened leaf, which
    // uses the closed form instead of allocating a table per leaf. A plain
    // pointer: an array here is retained and released on every copy of the
    // settings, and those atomic updates of one shared count serialised the
    // quadrature threads (several times slower on thin-walled meshes).
    let orderRatio: UnsafePointer<Double>?
    // An outer test piece is cut until, for every feature, its extent
    // across and along is at most this multiple of the distance.
    let splitRatio: Double
    // A test point this many source diameters away uses a direct source rule.
    let directRatio: Double
    let maxDepth: Int
    let minOrder: Int
    let maxOrder: Int

    // The same rule at another tolerance (a leaf's), without a table.
    func with(logTolerance: Double) -> BMQuadratureSettings {
        BMQuadratureSettings(logTolerance: logTolerance, orderRatio: nil,
                             splitRatio: splitRatio, directRatio: directRatio,
                             maxDepth: maxDepth, minOrder: minOrder, maxOrder: maxOrder)
    }

    // Order n meets the tolerance once logTolerance/(2 asinh(ratio)) <= n.
    // Allocated once and kept for the life of the process.
    private static func table(logTolerance: Double, maxOrder: Int) -> UnsafePointer<Double> {
        let table = UnsafeMutablePointer<Double>.allocate(capacity: maxOrder+1)
        table[0] = .infinity
        for n in 1...maxOrder { table[n] = sinh(logTolerance/(2*Double(n))) }
        return UnsafePointer(table)
    }

    // Calibrated on the Speaker2 LF mesh against a 1e-6 run (operator change
    // 6e-6) and on the thin-wall and lip references.
    static let standard = BMQuadratureSettings(
        logTolerance: log(1/1.0e-5),
        orderRatio: table(logTolerance: log(1/1.0e-5), maxOrder: 64),
        splitRatio: 2.0, directRatio: 0.5, maxDepth: 200, minOrder: 3, maxOrder: 64
    )

    // The outer rule of tier-1 units, whose inner integrals are exact
    // (bmStaticSource): tighter, so they meet the spec's 1e-6 block gate
    // against the golden pairs (tests/test_near_field_golden_native.py).
    static let statics = BMQuadratureSettings(
        logTolerance: log(1/bmStaticTolerance),
        orderRatio: table(logTolerance: log(1/bmStaticTolerance), maxOrder: 64),
        splitRatio: 2.0, directRatio: 0.5, maxDepth: 200, minOrder: 3, maxOrder: 64
    )
}

private let bmStaticTolerance = 1.0e-7

// Faces closer than this fraction of their size without sharing a vertex
// touch, intersect or coincide. Float32 vertex coordinates cannot resolve such
// a gap, so the solve is refused instead of integrated.
private let bmDegenerateSeparationRatio = 1.0e-6

// Gauss order for a panel whose nearest integrand singularity lies `ratio`
// panel lengths away (Bernstein-ellipse bound rho^(-2n) <= tolerance, with
// log(rho) = asinh(ratio)), raised for the oscillation of exp(ikr) over the
// panel. The tolerance order is the smallest n >= minOrder with
// ratio >= orderRatio[n], found by bisection in the decreasing table.
@inline(__always) private func bmOrder(
    _ ratio: Double, phase: Double, _ settings: BMQuadratureSettings
) -> Int {
    var lo = settings.minOrder, hi = settings.maxOrder
    if let table = settings.orderRatio {
        if ratio >= table[lo] {
            hi = lo
        } else {
            // ratio < table[lo]; hi is either sufficient or the cap.
            while hi-lo > 1 {
                let mid = (lo+hi) >> 1
                if ratio >= table[mid] { hi = mid } else { lo = mid }
            }
        }
    } else if ratio < 1.0e6 {
        let needed = (settings.logTolerance/(2*asinh(ratio))).rounded(.up)
        hi = needed >= Double(hi) ? hi : max(lo, Int(needed))
    } else {
        hi = lo
    }
    let order = max(hi, Int((0.5*phase).rounded(.up)) + 2)
    return min(order, settings.maxOrder)
}

// MARK: - Gauss–Legendre on [0, 1]

// Plain pointers into tables built once and kept for the process: the rule
// is fetched per ray in the polar quadrature, and arrays here are retained
// and released on every fetch, which made the threads contend on one shared
// count (profiled: retain/release took most of the CPU time on thin walls).
private struct BMGauss: @unchecked Sendable {
    let nodes: UnsafePointer<Double>
    let weights: UnsafePointer<Double>
    let count: Int
}

private func bmGaussRule(_ order: Int) -> (nodes: [Double], weights: [Double]) {
    var nodes: [Double] = [], weights: [Double] = []
    for i in 0..<order {
        var z = cos(Double.pi*(Double(i)+0.75)/(Double(order)+0.5))
        var derivative = 0.0
        for _ in 0..<100 {
            var p0 = 1.0, p1 = z
            if order > 1 {
                for j in 2...order {
                    let next = ((2*Double(j)-1)*z*p1-(Double(j)-1)*p0)/Double(j)
                    p0 = p1; p1 = next
                }
            } else {
                p0 = 1.0; p1 = z
            }
            derivative = Double(order)*(z*p1-p0)/(z*z-1)
            let step = p1/derivative
            z -= step
            if abs(step) < 1e-16 { break }
        }
        nodes.append((z+1)/2)
        weights.append(1/((1-z*z)*derivative*derivative))
    }
    return (nodes, weights)
}

nonisolated(unsafe) private let bmGaussTable: UnsafePointer<BMGauss> = {
    let table = UnsafeMutablePointer<BMGauss>.allocate(capacity: 65)
    for order in 0...64 {
        let rule = bmGaussRule(order)
        let nodes = UnsafeMutablePointer<Double>.allocate(capacity: max(1, order))
        let weights = UnsafeMutablePointer<Double>.allocate(capacity: max(1, order))
        for i in 0..<order { nodes[i] = rule.nodes[i]; weights[i] = rule.weights[i] }
        (table+order).initialize(to: BMGauss(nodes: nodes, weights: weights, count: order))
    }
    return UnsafePointer(table)
}()

// MARK: - Faces and distances

fileprivate struct BMFace {
    let v0: V3, v1: V3, v2: V3
    // Outward normal used by the kernels (mirrored for an image).
    let normal: V3
    // Unit normal of the vertex order; signed fan areas are measured with it.
    let plane: V3
    let curl0: V3, curl1: V3, curl2: V3
    let jacobian: Double
    let diameter: Double
    // Barycentric coordinates of an in-plane point p: l1 = (p-v0).dual1,
    // l2 = (p-v0).dual2.
    let dual1: V3, dual2: V3
    // Barycentric coordinates of v0, v1, v2 in the mesh face this piece was
    // cut from (the unit vectors for a whole face). Basis values are always
    // reported in the mesh face's P1 basis.
    let map0: V4, map1: V4, map2: V4

    func point(_ l1: Double, _ l2: Double) -> V3 {
        v0 + l1*(v1-v0) + l2*(v2-v0)
    }

    @inline(__always) func parentBasis(_ l: V4) -> V4 {
        l.x*map0 + l.y*map1 + l.z*map2
    }

    // Longest edge squared over twice the area; 1.15 for an equilateral face.
    var aspect: Double { diameter*diameter/jacobian }
    // Smallest altitude.
    var height: Double { jacobian/diameter }

    func vertex(_ index: Int) -> V3 { index == 0 ? v0 : (index == 1 ? v1 : v2) }
    func map(_ index: Int) -> V4 { index == 0 ? map0 : (index == 1 ? map1 : map2) }
}

// A piece of `parent` with the given corners (in the parent's orientation).
// Normal and basis curls are the parent's: they are constant on a flat face.
fileprivate func bmPiece(_ parent: BMFace, _ a: V3, _ b: V3, _ c: V3,
                         _ ma: V4, _ mb: V4, _ mc: V4) -> BMFace {
    let e0 = b-a, e1 = c-a
    let crossProduct = cross3(e0, e1)
    let jac = norm3(crossProduct)
    let g00 = dot3(e0, e0), g01 = dot3(e0, e1), g11 = dot3(e1, e1)
    let det = g00*g11-g01*g01
    return BMFace(
        v0: a, v1: b, v2: c, normal: parent.normal, plane: crossProduct/jac,
        curl0: parent.curl0, curl1: parent.curl1, curl2: parent.curl2,
        jacobian: jac, diameter: max(norm3(e0), norm3(e1), norm3(c-b)),
        dual1: (g11*e0-g01*e1)/det, dual2: (g00*e1-g01*e0)/det,
        map0: ma, map1: mb, map2: mc
    )
}

fileprivate func bmFace(_ geom: Geometry, _ tri: Int, _ mask: Int) -> BMFace {
    func vertex(_ local: Int) -> V3 {
        let id = geom.triangleVertex(tri, local)
        let p = mirrorPoint((geom.px[id], geom.py[id], geom.pz[id]), mask: mask)
        return V3(Double(p.0), Double(p.1), Double(p.2))
    }
    let mirrored = mirrorNormal(
        (geom.normal(tri, 0), geom.normal(tri, 1), geom.normal(tri, 2)), mask: mask
    )
    // An odd reflection reverses the surface orientation.
    return bmFace(vertex(0), vertex(1), vertex(2),
                  meshNormal: V3(Double(mirrored.0), Double(mirrored.1), Double(mirrored.2)),
                  orientation: mask.nonzeroBitCount.isMultiple(of: 2) ? 1 : -1)
}

// A whole face from its (possibly mirrored) corners, the side its kernel
// normal points to, and the surface orientation (-1 for an odd reflection).
fileprivate func bmFace(_ v0: V3, _ v1: V3, _ v2: V3, meshNormal: V3,
                        orientation: Double) -> BMFace {
    let e0 = v1-v0, e1 = v2-v0
    let crossProduct = cross3(e0, e1)
    let jac = norm3(crossProduct)
    // The float64 plane normal, oriented like the mesh normal. The float32
    // mesh normal is off-plane by ~1e-7, which gives coincident and coplanar
    // pairs a spurious log-singular dG/dn term.
    let n = (dot3(crossProduct, meshNormal) >= 0 ? 1.0 : -1.0)*crossProduct/jac
    // curl(phi_i) = n x grad(phi_i), grad(phi_i) = n x opposite_edge / jac.
    func curl(_ edge: V3) -> V3 {
        orientation*cross3(n, cross3(n, edge)/jac)
    }
    let a = dot3(e0, e0), b = dot3(e0, e1), c = dot3(e1, e1)
    let det = a*c-b*b
    return BMFace(
        v0: v0, v1: v1, v2: v2, normal: n, plane: crossProduct/jac,
        curl0: curl(v2-v1), curl1: curl(v0-v2), curl2: curl(v1-v0),
        jacobian: jac,
        diameter: max(norm3(e0), norm3(e1), norm3(v2-v1)),
        dual1: (c*e0-b*e1)/det, dual2: (a*e1-b*e0)/det,
        map0: V4(1, 0, 0, 0), map1: V4(0, 1, 0, 0), map2: V4(0, 0, 1, 0)
    )
}

private func bmClosestPointOnTriangle(_ p: V3, _ a: V3, _ b: V3, _ c: V3) -> V3 {
    let ab = b-a, ac = c-a, ap = p-a
    let d1 = dot3(ab, ap), d2 = dot3(ac, ap)
    if d1 <= 0 && d2 <= 0 { return a }
    let bp = p-b
    let d3 = dot3(ab, bp), d4 = dot3(ac, bp)
    if d3 >= 0 && d4 <= d3 { return b }
    let vc = d1*d4-d3*d2
    if vc <= 0 && d1 >= 0 && d3 <= 0 { return a+(d1/(d1-d3))*ab }
    let cp = p-c
    let d5 = dot3(ab, cp), d6 = dot3(ac, cp)
    if d6 >= 0 && d5 <= d6 { return c }
    let vb = d5*d2-d1*d6
    if vb <= 0 && d2 >= 0 && d6 <= 0 { return a+(d2/(d2-d6))*ac }
    let va = d3*d6-d5*d4
    if va <= 0 && (d4-d3) >= 0 && (d5-d6) >= 0 {
        return b+((d4-d3)/((d4-d3)+(d5-d6)))*(c-b)
    }
    let denominator = 1/(va+vb+vc)
    return a+ab*(vb*denominator)+ac*(vc*denominator)
}

private func bmPointSegmentDistance(_ p: V3, _ a: V3, _ b: V3) -> Double {
    let ab = b-a
    let length2 = dot3(ab, ab)
    if length2 <= 0 { return norm3(p-a) }
    let t = min(max(dot3(p-a, ab)/length2, 0), 1)
    return norm3(p-(a+t*ab))
}

private func bmSegmentSegmentDistance(_ p1: V3, _ q1: V3, _ p2: V3, _ q2: V3) -> Double {
    let d1 = q1-p1, d2 = q2-p2, r = p1-p2
    let a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r)
    var s = 0.0, t = 0.0
    if a <= 0 && e <= 0 { return norm3(p1-p2) }
    if a <= 0 {
        t = min(max(f/e, 0), 1)
    } else {
        let c = dot3(d1, r)
        if e <= 0 {
            s = min(max(-c/a, 0), 1)
        } else {
            let b = dot3(d1, d2)
            let denominator = a*e-b*b
            s = denominator > 0 ? min(max((b*f-c*e)/denominator, 0), 1) : 0
            t = (b*s+f)/e
            if t < 0 {
                t = 0; s = min(max(-c/a, 0), 1)
            } else if t > 1 {
                t = 1; s = min(max((b-c)/a, 0), 1)
            }
        }
    }
    return norm3((p1+s*d1)-(p2+t*d2))
}

private func bmSegmentTriangleDistance(_ a: V3, _ b: V3,
                                       _ t0: V3, _ t1: V3, _ t2: V3) -> Double {
    let normal = cross3(t1-t0, t2-t0)
    let ha = dot3(a-t0, normal), hb = dot3(b-t0, normal)
    if (ha < 0 && hb > 0) || (ha > 0 && hb < 0) {
        let c = a+(ha/(ha-hb))*(b-a)
        let e0 = t1-t0, e1 = t2-t0, rel = c-t0
        let d00 = dot3(e0, e0), d01 = dot3(e0, e1), d11 = dot3(e1, e1)
        let d20 = dot3(rel, e0), d21 = dot3(rel, e1)
        let det = d00*d11-d01*d01
        let l1 = (d11*d20-d01*d21)/det, l2 = (d00*d21-d01*d20)/det
        if l1 >= 0 && l2 >= 0 && l1+l2 <= 1 { return 0 }
    }
    var distance = min(norm3(a-bmClosestPointOnTriangle(a, t0, t1, t2)),
                       norm3(b-bmClosestPointOnTriangle(b, t0, t1, t2)))
    distance = min(distance, bmSegmentSegmentDistance(a, b, t0, t1))
    distance = min(distance, bmSegmentSegmentDistance(a, b, t1, t2))
    distance = min(distance, bmSegmentSegmentDistance(a, b, t2, t0))
    return distance
}

private func bmTriangleDistance(_ t: BMFace, _ s: BMFace) -> Double {
    var distance = bmSegmentTriangleDistance(s.v0, s.v1, t.v0, t.v1, t.v2)
    distance = min(distance, bmSegmentTriangleDistance(s.v1, s.v2, t.v0, t.v1, t.v2))
    distance = min(distance, bmSegmentTriangleDistance(s.v2, s.v0, t.v0, t.v1, t.v2))
    distance = min(distance, bmSegmentTriangleDistance(t.v0, t.v1, s.v0, s.v1, s.v2))
    distance = min(distance, bmSegmentTriangleDistance(t.v1, t.v2, s.v0, s.v1, s.v2))
    distance = min(distance, bmSegmentTriangleDistance(t.v2, t.v0, s.v0, s.v1, s.v2))
    return distance
}

// MARK: - Kernels

private struct BMPairConstants {
    let k: Double
    // Quadrature orders follow the oscillation of exp(i orderK r). It is k
    // for a direct assembly and the top of the band for a moment pass, so
    // one set of rules serves every frequency of the band.
    let orderK: Double
    let inverseK: Double
    let kNormalProduct: Double
    let testNormal: V3
    let sourceNormal: V3
    // curl(phi_a) . curl(psi_b), rows a.
    let curl0: V4, curl1: V4, curl2: V4

    init(_ test: BMFace, _ source: BMFace, k: Double, orderK: Double? = nil) {
        self.k = k
        self.orderK = orderK ?? k
        inverseK = 1/k
        kNormalProduct = k*dot3(test.normal, source.normal)
        testNormal = test.normal
        sourceNormal = source.normal
        func row(_ c: V3) -> V4 {
            V4(dot3(c, source.curl0), dot3(c, source.curl1), dot3(c, source.curl2), 0)
        }
        curl0 = row(test.curl0); curl1 = row(test.curl1); curl2 = row(test.curl2)
    }
}

// Real moments about k0 = 0; real and imaginary parts about any other centre.
@inline(__always) private func bmMomentComponents(k0: Double) -> Int { k0 == 0 ? 1 : 2 }

// Where the frequency-independent moment pass (see "Taylor moments" below)
// accumulates instead of evaluating exp(ikr). Plain pointers into per-worker
// scratch, so the hot loops never touch reference counts. Per term n and per
// component (real, then imaginary for a complex band):
//   inner: A = sum r^(n-3) ((y-x).n_y) psi(y), with r^(n-3) (x-y).n_x in A.w,
//          B = sum r^(n-1) psi(y);
//   block: C_a = sum phi_a A (rows a), G_a = sum phi_a B.
private struct BMMomentSink {
    let inner: UnsafeMutablePointer<V4>
    let block: UnsafeMutablePointer<V4>
    let terms: Int
    // Band centre: the moments carry exp(i k0 r). 0 means real moments.
    let k0: Double
    // The exact inner integrals (bmStaticSource) replace the inner
    // quadrature: set only in a real band, for tier-1 units and near units
    // below bmExactInnerSeparation. A pointer into the unit's scratch, so the
    // sink copied at every point stays small. On that path the r^(n-3)
    // moments of n = 1 stay zero; the quadrature paths accumulate them (their
    // coefficient is zero about k0 = 0 either way).
    var statics: UnsafePointer<BMStaticSink>? = nil
    var components: Int { bmMomentComponents(k0: k0) }
}

// Source integral at one test point: sum of c(x,y) psi(y), G and the RHS
// kernel G + (i/k) dG/dn_x. c = dG/dn_y + i k (n_x.n_y) G is the part of
// D - (i/k) H multiplying phi psi; the curl part is added once per pair.
private struct BMInner {
    var cRe = V4(), cIm = V4()
    var gRe = 0.0, gIm = 0.0
    var rhsRe = 0.0, rhsIm = 0.0
    var evaluations = 0
    var sink: BMMomentSink? = nil

    init(sink: BMMomentSink? = nil) {
        if let sink {
            sink.inner.update(repeating: V4(), count: 2*sink.components*sink.terms)
            self.sink = sink
        }
    }
}

// exp(ikr)/(4 pi r) = sum_n (ik)^n/n! r^(n-1)/(4 pi), and the dG/dr family
// exp(ikr)(ikr-1)/(4 pi r^2) = r sum_n (n-1)(ik)^n/n! r^(n-3)/(4 pi). With
// a sink, one kernel point adds r^(n-1)/(4 pi) and r^(n-3)/(4 pi) (times the
// projections and the basis) for every term, times exp(i k0 r) in a complex
// band; see bmContractMoments for the sums.
@inline(__always) private func bmKernel(
    _ acc: inout BMInner, delta: V3, sourceBasis: V4, weight: Double,
    _ pc: BMPairConstants
) {
    let r2 = dot3(delta, delta)
    if r2 <= 0 { return }
    let r = r2.squareRoot()
    if let m = acc.sink {
        var projected = dot3(delta, pc.sourceNormal)*sourceBasis
        projected.w = -dot3(delta, pc.testNormal)
        let inverseR2 = 1/r2
        var p = m.inner
        if m.k0 == 0 {
            var q1 = weight*0.07957747154594767/r
            for _ in 0..<m.terms {
                p[0] += (q1*inverseR2)*projected
                p[1] += q1*sourceBasis
                q1 *= r
                p += 2
            }
        } else {
            var sine = 0.0, cosine = 0.0
            __sincos(m.k0*r, &sine, &cosine)
            let scale = weight*0.07957747154594767/r
            var q1Re = cosine*scale, q1Im = sine*scale
            for _ in 0..<m.terms {
                p[0] += (q1Re*inverseR2)*projected
                p[1] += q1Re*sourceBasis
                p[2] += (q1Im*inverseR2)*projected
                p[3] += q1Im*sourceBasis
                q1Re *= r; q1Im *= r
                p += 4
            }
        }
        acc.evaluations += 1
        return
    }
    var sine = 0.0, cosine = 0.0
    __sincos(pc.k*r, &sine, &cosine)
    let scale = weight*0.07957747154594767/r
    let gRe = cosine*scale, gIm = sine*scale
    let a = -1/r2, b = pc.k/r
    let dRe = gRe*a-gIm*b, dIm = gRe*b+gIm*a
    let sourceProjection = dot3(delta, pc.sourceNormal)
    let testProjection = -dot3(delta, pc.testNormal)
    acc.cRe += (dRe*sourceProjection-pc.kNormalProduct*gIm)*sourceBasis
    acc.cIm += (dIm*sourceProjection+pc.kNormalProduct*gRe)*sourceBasis
    acc.gRe += gRe
    acc.gIm += gIm
    acc.rhsRe += gRe-dIm*testProjection*pc.inverseK
    acc.rhsIm += gIm+dRe*testProjection*pc.inverseK
    acc.evaluations += 1
}

// A finished 3x3 matrix block (rows a) and 3-entry RHS block, float64.
fileprivate struct BMBlock {
    var mRe0 = V4(), mRe1 = V4(), mRe2 = V4()
    var mIm0 = V4(), mIm1 = V4(), mIm2 = V4()
    var rhsRe = V4(), rhsIm = V4()
    var gRe = 0.0, gIm = 0.0
    var evaluations = 0
    var leaves = 0
    var depthLimited = 0
    // Set for the moment pass: the integration adds moments, not values.
    var sink: BMMomentSink? = nil

    @inline(__always) mutating func add(_ inner: BMInner, testBasis tb: V4, weight: Double) {
        let t0 = weight*tb.x, t1 = weight*tb.y, t2 = weight*tb.z
        evaluations += inner.evaluations
        if let m = sink {
            var a = m.inner, c = m.block
            for _ in 0..<(m.terms*m.components) {
                let sa = a[0], sb = a[1]
                c[0] += t0*sa; c[1] += t1*sa; c[2] += t2*sa
                c[3] += t0*sb; c[4] += t1*sb; c[5] += t2*sb
                a += 2; c += 6
            }
            return
        }
        mRe0 += t0*inner.cRe; mRe1 += t1*inner.cRe; mRe2 += t2*inner.cRe
        mIm0 += t0*inner.cIm; mIm1 += t1*inner.cIm; mIm2 += t2*inner.cIm
        rhsRe += (weight*inner.rhsRe)*tb
        rhsIm += (weight*inner.rhsIm)*tb
        gRe += weight*inner.gRe
        gIm += weight*inner.gIm
    }

    // One kernel point (the Duffy rules, whose inner sum has one point).
    @inline(__always) mutating func addPoint(
        delta: V3, sourceBasis: V4, testBasis tb: V4, weight: Double, _ pc: BMPairConstants
    ) {
        var inner = BMInner(sink: sink)
        bmKernel(&inner, delta: delta, sourceBasis: sourceBasis, weight: weight, pc)
        add(inner, testBasis: tb, weight: 1)
    }

    mutating func add(_ other: BMBlock) {
        mRe0 += other.mRe0; mRe1 += other.mRe1; mRe2 += other.mRe2
        mIm0 += other.mIm0; mIm1 += other.mIm1; mIm2 += other.mIm2
        rhsRe += other.rhsRe; rhsIm += other.rhsIm
        evaluations += other.evaluations
        leaves += other.leaves
        depthLimited += other.depthLimited
    }

    // -(i/k) G curl.curl completes D - (i/k) H.
    mutating func finish(_ pc: BMPairConstants) {
        let re = gIm*pc.inverseK, im = -gRe*pc.inverseK
        mRe0 += re*pc.curl0; mRe1 += re*pc.curl1; mRe2 += re*pc.curl2
        mIm0 += im*pc.curl0; mIm1 += im*pc.curl1; mIm2 += im*pc.curl2
        gRe = 0; gIm = 0
    }
}

// MARK: - Duffy rules

private struct BMDuffyRule: Sendable {
    let tx: [Double], ty: [Double], sx: [Double], sy: [Double], w: [Double]
}

// The same Sauter–Schwab/Duffy maps as the float32 rule in main.swift, in
// float64: kind 1 coincident, 2 shared edge, 3 shared vertex.
private func bmDuffyRule(kind: Int, order: Int) -> BMDuffyRule {
    let rule = bmGaussTable[order]
    var tx: [Double] = [], ty: [Double] = [], sx: [Double] = [], sy: [Double] = []
    var w: [Double] = []
    func append(_ a: Double, _ b: Double, _ c: Double, _ d: Double, _ weight: Double) {
        tx.append(a-b); ty.append(b); sx.append(c-d); sy.append(d); w.append(weight)
    }
    let xs = rule.nodes, ws = rule.weights
    for a in 0..<rule.count {
        for b in 0..<rule.count {
            for c in 0..<rule.count {
                for d in 0..<rule.count {
                    let xi = xs[b], eta1 = xs[a], eta2 = xs[c], eta3 = xs[d]
                    let eta12 = eta1*eta2, eta123 = eta12*eta3
                    let base = ws[a]*ws[b]*ws[c]*ws[d]
                    if kind == 1 {
                        let weight = base*xi*xi*xi*eta1*eta1*eta2
                        append(xi, xi*(1-eta1+eta12), xi*(1-eta123), xi*(1-eta1), weight)
                        append(xi*(1-eta123), xi*(1-eta1), xi, xi*(1-eta1+eta12), weight)
                        append(xi, xi*(eta1-eta12+eta123), xi*(1-eta12), xi*(eta1-eta12), weight)
                        append(xi*(1-eta12), xi*(eta1-eta12), xi, xi*(eta1-eta12+eta123), weight)
                        append(xi*(1-eta123), xi*(eta1-eta123), xi, xi*(eta1-eta12), weight)
                        append(xi, xi*(eta1-eta12), xi*(1-eta123), xi*(eta1-eta123), weight)
                    } else if kind == 2 {
                        let weight = base*xi*xi*xi*eta1*eta1
                        append(xi, xi*eta1*eta3, xi*(1-eta12), xi*eta1*(1-eta2), weight)
                        append(xi, xi*eta1, xi*(1-eta123), xi*eta1*eta2*(1-eta3), weight*eta2)
                        append(xi*(1-eta12), xi*eta1*(1-eta2), xi, xi*eta123, weight*eta2)
                        append(xi*(1-eta123), xi*eta12*(1-eta3), xi, xi*eta1, weight*eta2)
                        append(xi*(1-eta123), xi*eta1*(1-eta2*eta3), xi, xi*eta12, weight*eta2)
                    } else {
                        let weight = base*xi*xi*xi*eta2
                        append(xi, xi*eta1, xi*eta2, xi*eta2*eta3, weight)
                        append(xi*eta2, xi*eta2*eta3, xi, xi*eta1, weight)
                    }
                }
            }
        }
    }
    return BMDuffyRule(tx: tx, ty: ty, sx: sx, sy: sy, w: w)
}

// Duffy orders by pair closeness (see bmDuffyOrder).
private let bmDuffyOrders = [5, 6, 8, 10, 16]
private let bmDuffyRuleTable: [Int: [BMDuffyRule]] = Dictionary(
    uniqueKeysWithValues: bmDuffyOrders.map { order in
        (order, [1, 2, 3].map { bmDuffyRule(kind: $0, order: order) })
    }
)

@inline(__always) private func bmRemapSingular(
    _ x: Double, _ y: Double, kind: Int, local1: Int, local2: Int
) -> (Double, Double) {
    if kind == 1 { return (x, y) }
    func ref(_ local: Int) -> (Double, Double) {
        (local == 1 ? 1 : 0, local == 2 ? 1 : 0)
    }
    if kind == 2 {
        let a = ref(local1), b = ref(local2), c = ref(3-local1-local2)
        return (a.0+x*(b.0-a.0)+y*(c.0-a.0), a.1+x*(b.1-a.1)+y*(c.1-a.1))
    }
    if local1 == 0 { return (x, y) }
    if local1 == 1 { return (1-x-y, y) }
    return (x, 1-x-y)
}

// MARK: - Near pairs

// Direct collapsed Gauss rule over the source for a well separated point.
@inline(__always) private func bmDirectSource(
    _ acc: inout BMInner, x: V3, source s: BMFace, order: Int, _ pc: BMPairConstants
) {
    let rule = bmGaussTable[order]
    let e0 = s.v1-s.v0, e1 = s.v2-s.v0
    for i in 0..<order {
        let u = rule.nodes[i]
        let wu = rule.weights[i]*u*s.jacobian
        for j in 0..<order {
            let v = rule.nodes[j]
            let l1 = u*(1-v), l2 = u*v
            bmKernel(&acc, delta: (s.v0-x)+l1*e0+l2*e1,
                     sourceBasis: s.parentBasis(V4(1-u, l1, l2, 0)),
                     weight: wu*rule.weights[j], pc)
        }
    }
}

// Nodes and weights on [0, 1] for an integrand that is nearly singular at
// `center` (possibly outside the interval), at complex distance `width`:
// the sinh substitution x = center + width*sinh(t) makes it analytic in a
// strip of half-width pi/2 about the real t axis, so one Gauss rule whose
// order grows with log(1/width) replaces geometric grading.
@inline(__always) private func bmNearRule(
    center: Double, width: Double, phase: Double, _ settings: BMQuadratureSettings,
    _ body: (Double, Double) -> Void
) {
    if width >= 0.5 || width <= 0 {
        let dx = center < 0 ? -center : (center > 1 ? center-1 : 0)
        let ratio = width > 0 ? (dx*dx+width*width).squareRoot() : 1.0e9
        let order = bmOrder(ratio, phase: phase, settings)
        let rule = bmGaussTable[order]
        for i in 0..<order { body(rule.nodes[i], rule.weights[i]) }
        return
    }
    let t0 = asinh(-center/width), t1 = asinh((1-center)/width)
    let span = t1-t0
    let order = bmOrder(Double.pi/span, phase: phase, settings)
    let rule = bmGaussTable[order]
    let halfWidth = 0.5*width
    for i in 0..<order {
        // sinh and cosh from one exp.
        let e = exp(t0+span*rule.nodes[i])
        let inverse = 1/e
        body(center+halfWidth*(e-inverse), span*rule.weights[i]*halfWidth*(e+inverse))
    }
}

// Source integral in polar coordinates about the projection p of x onto the
// source plane. The three fan triangles (p, v_i, v_j) carry signed areas, so
// the decomposition is exact for p inside or outside the face. Along each
// edge the ray end point is placed by a sinh rule about the foot of p (width:
// the distance of x from the edge line), and along each ray by a sinh rule
// about p (width: the height of x), so neither a thin gap nor a point close
// to an edge needs extra panels.
private func bmPolarSource(
    _ acc: inout BMInner, x: V3, projection p: V3, height h: Double,
    projectionBasis lp: V4, source s: BMFace, _ pc: BMPairConstants,
    _ settings: BMQuadratureSettings
) {
    let absH = abs(h)
    for edge in 0..<3 {
        let vi = edge == 0 ? s.v0 : (edge == 1 ? s.v1 : s.v2)
        let vj = edge == 0 ? s.v1 : (edge == 1 ? s.v2 : s.v0)
        let bi = s.map(edge), bj = s.map((edge+1)%3)
        let signedArea = dot3(cross3(vi-p, vj-p), s.plane)
        if abs(signedArea) <= 1e-14*s.jacobian { continue }
        let e = vj-vi
        let length2 = dot3(e, e)
        let length = length2.squareRoot()
        let alpha0 = dot3(p-vi, e)/length2
        let lineDistance = norm3(p-(vi+alpha0*e))
        let width = (lineDistance*lineDistance+absH*absH).squareRoot()/length
        bmNearRule(center: alpha0, width: width, phase: pc.orderK*length, settings) { alpha, wAlpha in
            let q = vi+alpha*e
            let ray = q-p
            let rayLength = norm3(ray)
            if rayLength <= 0 { return }
            let qBasis = (1-alpha)*bi+alpha*bj
            let scale = wAlpha*signedArea
            bmNearRule(center: 0, width: absH/rayLength, phase: pc.orderK*rayLength,
                       settings) { rho, wRho in
                // y - x without cancellation: the offset of p from x is
                // exactly -h n.
                bmKernel(&acc, delta: rho*ray-h*s.plane,
                         sourceBasis: (1-rho)*lp+rho*qBasis,
                         weight: scale*wRho*rho, pc)
            }
        }
    }
}

// MARK: - Exact static inner integrals
//
// About k0 = 0 every moment is an integral of a power of r over the flat
// source face, which the Wilton/Graglia recursions give in closed form at any
// test point (docs/near-field-moments.md, section 4). In a real band they
// replace the inner quadrature for every term of every tier-1 unit and every
// near unit below bmExactInnerSeparation. The adaptive outer rule over the
// test face is unchanged, except that tier-1 units take a tighter tolerance
// and contact floor (BMQuadratureSettings.statics, bmStaticFloor).

// Tier 1 (docs/near-field-moments.md, section 3): faces sharing no vertex
// closer than this fraction of the larger face diameter, touching pairs
// whose closeness (bmCloseness) is below the second value, and touching
// pairs of the spec's band (closeness below bmBandCloseness) that fold
// (bmFolds).
private let bmStaticSeparation = 0.1
private let bmStaticCloseness = 0.15
private let bmBandCloseness = 0.3
// Fold test of an edge contact: a right angle is a cosine within this of
// zero, and a right-angle contact folds below this closeness.
private let bmRightAngleTolerance = 1.0e-3
private let bmRightAngleSkew = 0.2
// Contact floor of the outer grading for tier-1 units, as a fraction of the
// smaller face height. The spec requires 1e-6 or less: 1e-4 leaves up to
// 3e-6 on a vertex contact folded over a sliver.
private let bmStaticFloor = 1.0e-6

// Source-face quantities of the exact inner integrals, built once per unit.
private struct BMStaticFace {
    // Edge e runs from a_e along unit t_e for L_e; m_e = t_e x n_o is its
    // outward in-plane normal (n_o the geometric normal of the vertex order).
    let a0: V3, a1: V3, a2: V3
    let t0: V3, t1: V3, t2: V3
    let m0: V3, m1: V3, m2: V3
    let length: SIMD3<Double>
    // Kernel normal n_y (+-n_o); heights are measured along it.
    let normal: V3
    // psi_j(rho) = map0 + gradX (rho - v0).x + gradY (rho - v0).y + gradZ
    // (rho - v0).z: the parent face's P1 bases, as V4 over j.
    let map0: V4, gradX: V4, gradY: V4, gradZ: V4
    let coplanar: Double

    init(_ s: BMFace) {
        a0 = s.v0; a1 = s.v1; a2 = s.v2
        let e0 = s.v1-s.v0, e1 = s.v2-s.v1, e2 = s.v0-s.v2
        length = SIMD3(norm3(e0), norm3(e1), norm3(e2))
        t0 = e0/length.x; t1 = e1/length.y; t2 = e2/length.z
        m0 = cross3(t0, s.plane); m1 = cross3(t1, s.plane); m2 = cross3(t2, s.plane)
        normal = s.normal
        // Barycentric l1 = (rho - v0).dual1, l2 = (rho - v0).dual2 of the
        // piece, mapped to the parent basis.
        let g1 = s.map1-s.map0, g2 = s.map2-s.map0
        map0 = s.map0
        gradX = s.dual1.x*g1+s.dual2.x*g2
        gradY = s.dual1.y*g1+s.dual2.y*g2
        gradZ = s.dual1.z*g1+s.dual2.z*g2
        coplanar = 1e-12*s.diameter
    }

    @inline(__always) func gradient(_ v: V3) -> V4 { v.x*gradX+v.y*gradY+v.z*gradZ }
    @inline(__always) func basis(_ p: V3) -> V4 { map0+gradient(p-a0) }
}

// A unit's source face for bmStaticSource and per-worker scratch of
// bmStaticScratchCount(terms) entries.
private struct BMStaticSink {
    let face: BMStaticFace
    let scratch: UnsafeMutablePointer<V4>
    // Tier 1: the outer rule takes the static tolerance and contact floor.
    let tier1: Bool
}

@inline(__always) private func bmStaticScratchCount(terms: Int) -> Int { terms+2 }

// A real band's moment pass takes the exact inner integrals for every
// tier-1 unit, and for the other near units of the spec's set P: faces
// sharing no vertex closer than this fraction of the larger diameter. Their
// outer rule is unchanged. Measured single-threaded per pair (27 Nov 2026),
// the exact inner integrals are 4.5-15x faster than the polar inner rule for
// 0.15 <= s < 0.5 and agree with it to its 1e-5 tolerance. Beyond P the gain
// is under 2x, and the quadrature rules there are left as they were. Touching
// pairs outside tier 1 keep their Duffy rules, which are 2-18x faster there
// than the graded outer rule.
private let bmExactInnerSeparation = 0.5

// The moments of every term at test point x, exactly: with
// d = (x - y).n_y, rho0 = x - d n_y and, per edge, P0 = (a - rho0).m,
// l- = (a - rho0).t, l+ = l- + L, R0^2 = P0^2 + d^2, R+- = sqrt(R0^2 + l+-^2):
//   K_-1 = int_e R^-1 dl (three forms, no cancellation), K_0 = L,
//   K_q = (q R0^2 K_(q-2) + l+ R+^q - l- R-^q)/(q+1);
//   d I_-3 = sign(d) Omega, I_-1 = -|d| Omega + sum P0 K_-1,
//   I_q = (q d^2 I_(q-2) + sum P0 K_q)/(q+2);
//   V_-3 = -sum m K_-1, V_q = sum m K_(q+2)/(q+2),
// with I_q = int R^q dS and V_q = int (rho - rho0) R^q dS. Then
//   int psi R^(n-1) = psi(rho0) I_(n-1) + grad psi . V_(n-1),
//   int psi R^(n-3) (y-x).n_y = -d [psi(rho0) I_(n-3) + grad psi . V_(n-3)],
//   int R^(n-3) (x-y).n_x = d (n_x.n_y) I_(n-3) - n_x . V_(n-3),
// with d I_-3 read as sign(d) Omega at n = 0. The r^(n-3) family of n = 1 is
// left at zero: its coefficient is zero about k0 = 0. An edge with P0 = 0
// adds nothing to the P0 K sums or the solid angle; K_-1 is infinite only
// for x on the edge segment itself, which an interior test point of a face
// that does not cross the source never is.
@inline(__always) private func bmStaticSource(
    _ acc: inout BMInner, x: V3, source unit: UnsafePointer<BMStaticSink>, testNormal: V3,
    terms: Int
) {
    let scratch = unit.pointee.scratch
    let f = unit.pointee.face
    var d = dot3(x-f.a0, f.normal)
    if abs(d) <= f.coplanar { d = 0 }
    let absD = abs(d)
    let rho0 = x-d*f.normal
    let w0 = f.a0-rho0, w1 = f.a1-rho0, w2 = f.a2-rho0
    let p0 = SIMD3(dot3(w0, f.m0), dot3(w1, f.m1), dot3(w2, f.m2))
    let lm = SIMD3(dot3(w0, f.t0), dot3(w1, f.t1), dot3(w2, f.t2))
    let lp = lm+f.length
    let r0sq = p0*p0+d*d
    let rm = (r0sq+lm*lm).squareRoot(), rp = (r0sq+lp*lp).squareRoot()
    var omega = 0.0
    var kLog = SIMD3<Double>()
    let tiny = Double.leastNormalMagnitude
    for e in 0..<3 {
        if p0[e] != 0 {
            omega += atan2(p0[e]*lp[e], r0sq[e]+absD*rp[e])
                - atan2(p0[e]*lm[e], r0sq[e]+absD*rm[e])
        }
        if lm[e] >= 0 {
            kLog[e] = log((rp[e]+lp[e])/max(rm[e]+lm[e], tiny))
        } else if lp[e] <= 0 {
            kLog[e] = log((rm[e]-lm[e])/max(rp[e]-lp[e], tiny))
        } else {
            kLog[e] = log((rp[e]+lp[e])*(rm[e]-lm[e])/max(r0sq[e], tiny))
        }
    }
    @inline(__always) func edgeSum(_ k: SIMD3<Double>) -> V3 { k.x*f.m0+k.y*f.m1+k.z*f.m2 }
    // scratch[q+3] holds V_q in xyz and I_q in w, q = -3 and -1 ... terms-2.
    let v3 = -edgeSum(kLog)
    scratch[0] = V4(v3.x, v3.y, v3.z, 0)
    scratch[2].w = -absD*omega+(p0*kLog).sum()
    if terms >= 2 { scratch[3].w = 0.5*(p0*f.length).sum() }
    var kBefore = kLog, kLast = f.length
    var rpq = SIMD3<Double>(repeating: 1), rmq = rpq
    let d2 = d*d
    var q = 1
    while q <= terms {
        rpq *= rp; rmq *= rm
        let kq = (Double(q)*r0sq*kBefore+lp*rpq-lm*rmq)/Double(q+1)
        kBefore = kLast; kLast = kq
        // V_(q-2) needs K_q; I_q needs I_(q-2).
        let v = edgeSum(kq)/Double(q)
        scratch[q+1] = V4(v.x, v.y, v.z, scratch[q+1].w)
        if q <= terms-2 {
            scratch[q+3].w = (Double(q)*d2*scratch[q+1].w+(p0*kq).sum())/Double(q+2)
        }
        q += 1
    }
    let normalProduct = dot3(testNormal, f.normal)
    let signedOmega = d > 0 ? omega : (d < 0 ? -omega : 0)
    let psi0 = f.basis(rho0)
    let scale = 0.07957747154594767  // 1/(4 pi)
    var p = acc.sink!.inner
    for n in 0..<terms {
        // r^(n-1): q = n - 1.
        let g = scratch[n+2]
        p[1] += scale*(g.w*psi0+f.gradient(V3(g.x, g.y, g.z)))
        if n != 1 {
            // r^(n-3): q = n - 3, or V_-3 and sign(d) Omega at n = 0.
            let h = scratch[n == 0 ? 0 : n]
            let v = V3(h.x, h.y, h.z)
            let dI = n == 0 ? signedOmega : d*h.w
            var a = -(dI*psi0+d*f.gradient(v))
            a.w = dI*normalProduct-dot3(testNormal, v)
            p[0] += scale*a
        }
        p += 2
    }
    acc.evaluations += 1
}

private func bmSourceIntegral(
    x: V3, source s: BMFace, _ pc: BMPairConstants, _ settings: BMQuadratureSettings,
    sink: BMMomentSink?
) -> BMInner {
    var acc = BMInner(sink: sink)
    if let sink, let statics = sink.statics {
        bmStaticSource(&acc, x: x, source: statics, testNormal: pc.testNormal, terms: sink.terms)
        return acc
    }
    var h = dot3(x-s.v0, s.plane)
    // Coplanar to rounding: a nonzero height here only adds cancellation.
    if abs(h) <= 1e-12*s.diameter { h = 0 }
    let p = x-h*s.plane
    let rel = p-s.v0
    let l1 = dot3(rel, s.dual1), l2 = dot3(rel, s.dual2), l0 = 1-l1-l2
    var planeDistance = 0.0
    if l0 < 0 || l1 < 0 || l2 < 0 {
        planeDistance = min(bmPointSegmentDistance(p, s.v0, s.v1),
                            bmPointSegmentDistance(p, s.v1, s.v2),
                            bmPointSegmentDistance(p, s.v2, s.v0))
    }
    let distance = (h*h+planeDistance*planeDistance).squareRoot()
    let ratio = distance/s.diameter
    if ratio >= settings.directRatio {
        let order = bmOrder(ratio, phase: pc.orderK*s.diameter, settings)
        bmDirectSource(&acc, x: x, source: s, order: order, pc)
    } else {
        bmPolarSource(&acc, x: x, projection: p, height: h,
                      projectionBasis: s.parentBasis(V4(l0, l1, l2, 0)),
                      source: s, pc, settings)
    }
    return acc
}

// MARK: - Outer (test face) integration

// Leaves with less than 1/bmLeafShareFactor of the test face area get a
// relative tolerance loosened by that share, never beyond this.
private let bmLeafShareFactor = 100.0
private let bmLeafMaximumTolerance = 1.0e-2

// As a function of the test point x, the source integral is analytic except
// near the source: it varies on the scale of the distance from x to the
// source edges, and to the segment where the test plane cuts the source.
// Those segments are the features the outer quadrature is graded towards.
private struct BMFeature {
    let a: V3, b: V3
}

private struct BMPairGeometry {
    let features: [BMFeature]
    // Distances are clamped to this (bmSingularFloor, or bmStaticFloor for
    // tier-1 units, times the smaller face height).
    // Touching pairs, and walls thinner than it, reach it: the outer
    // integrand stays bounded there, so a strip of this width next to the
    // feature contributes at most its area fraction to the error.
    let floor: Double
}

private func bmPairGeometry(test t: BMFace, source s: BMFace, floor: Double) -> BMPairGeometry {
    var features = [BMFeature(a: s.v0, b: s.v1), BMFeature(a: s.v1, b: s.v2),
                    BMFeature(a: s.v2, b: s.v0)]
    let heights = [dot3(s.v0-t.v0, t.plane), dot3(s.v1-t.v0, t.plane), dot3(s.v2-t.v0, t.plane)]
    let tolerance = 1e-12*max(s.diameter, t.diameter)
    func side(_ h: Double) -> Int { h > tolerance ? 1 : (h < -tolerance ? -1 : 0) }
    var crossing: [V3] = []
    for i in 0..<3 {
        let j = (i+1)%3
        if side(heights[i])*side(heights[j]) < 0 {
            let f = heights[i]/(heights[i]-heights[j])
            crossing.append(s.vertex(i)+f*(s.vertex(j)-s.vertex(i)))
        } else if side(heights[i]) == 0
                    && side(heights[j])*side(heights[(i+2)%3]) < 0 {
            crossing.append(s.vertex(i))
        }
    }
    if crossing.count == 2 && norm3(crossing[1]-crossing[0]) > tolerance {
        features.append(BMFeature(a: crossing[0], b: crossing[1]))
    }
    return BMPairGeometry(features: features, floor: floor)
}

private func bmPolygonSegmentDistance(_ p: [V3], _ a: V3, _ b: V3) -> Double {
    var distance = Double.infinity
    for i in 1..<(p.count-1) {
        distance = min(distance, bmSegmentTriangleDistance(a, b, p[0], p[i], p[i+1]))
    }
    return distance
}

private func bmPolygonPointDistance(_ p: [V3], _ q: V3) -> Double {
    var distance = Double.infinity
    for i in 1..<(p.count-1) {
        distance = min(distance, norm3(q-bmClosestPointOnTriangle(q, p[0], p[i], p[i+1])))
    }
    return distance
}

// Split a convex polygon (corners as test-face barycentric coordinates, with
// a scalar coordinate per corner) at `level` into the parts below and above.
private func bmSplitPolygon(_ polygon: [V4], _ values: [Double], at level: Double)
    -> (below: [V4], above: [V4]) {
    var below: [V4] = [], above: [V4] = []
    below.reserveCapacity(polygon.count+1); above.reserveCapacity(polygon.count+1)
    for i in polygon.indices {
        let j = (i+1)%polygon.count
        let si = values[i], sj = values[j]
        if si <= level { below.append(polygon[i]) }
        if si >= level { above.append(polygon[i]) }
        if (si < level && sj > level) || (si > level && sj < level) {
            let cut = polygon[i]+((level-si)/(sj-si))*(polygon[j]-polygon[i])
            below.append(cut); above.append(cut)
        }
    }
    return (below, above)
}

// Integrate the source integral over one convex test piece with collapsed
// Gauss rules on its fan triangles.
private func bmIntegrateTestPolygon(
    _ block: inout BMBlock, test t: BMFace, source s: BMFace, polygon: [V4],
    order: Int, _ pc: BMPairConstants, _ settings: BMQuadratureSettings
) {
    let rule = bmGaussTable[order]
    let b0 = polygon[0]
    let p0 = t.point(b0.y, b0.z)
    for corner in 1..<(polygon.count-1) {
        let b1 = polygon[corner], b2 = polygon[corner+1]
        let area = norm3(cross3(t.point(b1.y, b1.z)-p0, t.point(b2.y, b2.z)-p0))
        if area <= 0 { continue }
        for i in 0..<order {
            let u = rule.nodes[i]
            let wu = rule.weights[i]*u*area
            for j in 0..<order {
                let v = rule.nodes[j]
                let basis = b0+u*((1-v)*(b1-b0)+v*(b2-b0))
                let inner = bmSourceIntegral(x: t.point(basis.y, basis.z), source: s, pc, settings,
                                             sink: block.sink)
                block.add(inner, testBasis: t.parentBasis(basis), weight: wu*rule.weights[j])
            }
        }
    }
}

// Anisotropic adaptive outer quadrature. For each feature segment a piece
// must be small against the distance to the segment across it, and against
// the distance to where the singularity changes along it (the segment's
// end points, or where it leaves the test plane). A piece violating either is
// cut parallel or perpendicular to the segment, so a strip next to a long
// edge is graded towards the edge and, separately, towards the edge's ends.
// Cost grows with log(size/distance) in each direction, not size/distance,
// so thin walls and slivers stay cheap. Gauss orders follow the final ratio.
private func bmOuter(
    _ block: inout BMBlock, test t: BMFace, source s: BMFace, geometry g: BMPairGeometry,
    polygon: [V4], depth: Int, _ pc: BMPairConstants, _ settings: BMQuadratureSettings
) {
    let points = polygon.map { t.point($0.y, $0.z) }
    var diameter = 0.0
    for i in points.indices {
        for j in (i+1)..<points.count { diameter = max(diameter, norm3(points[j]-points[i])) }
    }
    if diameter <= 0 { return }
    let n = t.plane
    let c = settings.splitRatio
    var worst = 1.0
    var ratio = Double.infinity
    var cutDirection = V3(), cutOrigin = V3(), cutCenter = 0.0, cutScale = 0.0
    for feature in g.features {
        let d = max(bmPolygonSegmentDistance(points, feature.a, feature.b), g.floor)
        let segment = feature.b-feature.a
        let length = norm3(segment)
        let rise = dot3(segment, n)
        let inPlane = segment-rise*n
        let inPlaneLength = norm3(inPlane)
        var tau: V3
        if inPlaneLength > 1e-9*length {
            tau = inPlane/inPlaneLength
        } else {
            // Normal to the test plane: a point singularity; any direction.
            let e = points[1]-points[0]
            tau = (e-dot3(e, n)*n)/norm3(e-dot3(e, n)*n)
        }
        let perp = cross3(n, tau)
        // Along the segment the singularity changes at its end points and,
        // if it rises out of the test plane, over d / sin(rise angle).
        let aDistance = bmPolygonPointDistance(points, feature.a)
        let bDistance = bmPolygonPointDistance(points, feature.b)
        var along = max(min(aDistance, bDistance), g.floor)
        var alongCenter = aDistance <= bDistance ? 0.0 : dot3(segment, tau)
        let sinRise = length > 0 ? abs(rise)/length : 1
        if sinRise*along > d {
            along = d/sinRise
            // Closest approach of the segment's line to the test plane.
            let ha = dot3(feature.a-points[0], n)
            let fraction = rise != 0 ? min(max(-ha/rise, 0), 1) : 0
            alongCenter = fraction*dot3(segment, tau)
        }
        along = max(along, d)
        var uLo = Double.infinity, uHi = -Double.infinity
        var vLo = Double.infinity, vHi = -Double.infinity
        for p in points {
            let u = dot3(p-feature.a, perp), v = dot3(p-feature.a, tau)
            uLo = min(uLo, u); uHi = max(uHi, u); vLo = min(vLo, v); vHi = max(vHi, v)
        }
        let across = uHi-uLo, lengthAlong = vHi-vLo
        ratio = min(ratio, d/max(across, 1e-300), along/max(lengthAlong, 1e-300))
        if across > c*d*worst {
            worst = across/(c*d)
            cutDirection = perp; cutOrigin = feature.a; cutCenter = 0; cutScale = c*d
        }
        if lengthAlong > c*along*worst {
            worst = lengthAlong/(c*along)
            cutDirection = tau; cutOrigin = feature.a; cutCenter = alongCenter; cutScale = c*along
        }
    }
    if worst <= 1 || depth >= settings.maxDepth {
        // A leaf holding a small share of the test face needs a
        // proportionally smaller relative accuracy: its integrand is bounded
        // like the rest, so the absolute error budget is shared by area.
        var leaf = settings
        var area = 0.0
        for i in 1..<(points.count-1) {
            area += norm3(cross3(points[i]-points[0], points[i+1]-points[0]))
        }
        let share = bmLeafShareFactor*area/t.jacobian
        if share < 1 {
            leaf = settings.with(logTolerance: max(log(1/bmLeafMaximumTolerance),
                                                   settings.logTolerance+log(share)))
        }
        let order = bmOrder(ratio, phase: pc.orderK*diameter, leaf)
        bmIntegrateTestPolygon(&block, test: t, source: s, polygon: polygon,
                               order: order, pc, leaf)
        block.leaves += 1
        if worst > 1 { block.depthLimited += 1 }
        return
    }
    let values = points.map { dot3($0-cutOrigin, cutDirection) }
    let lo = values.min()!, hi = values.max()!
    let extent = hi-lo
    var level: Double
    if cutCenter > lo+1e-3*extent && cutCenter < hi-1e-3*extent {
        // Put the singular line or point on a piece boundary first.
        level = cutCenter
    } else if cutCenter <= lo+1e-3*extent {
        level = lo+cutScale
    } else {
        level = hi-cutScale
    }
    // A cut near the far side only shaves a sliver; halve instead.
    if level <= lo+1e-3*extent || level >= hi-1e-3*extent || cutScale >= 0.5*extent {
        level = 0.5*(lo+hi)
    }
    let (below, above) = bmSplitPolygon(polygon, values, at: level)
    for piece in [below, above] where piece.count >= 3 {
        bmOuter(&block, test: t, source: s, geometry: g, polygon: piece,
                depth: depth+1, pc, settings)
    }
}

// One outer piece of the test face for parallel work: a sub-triangle of the
// test face of a near pair, as barycentric corners.
fileprivate struct BMNearItem {
    let pair: Int
    let b0: V4, b1: V4, b2: V4
}

// MARK: - Singular pairs

// A Duffy (Sauter-Schwab) rule removes the singularity at the shared vertex,
// edge or face, but converges slowly when anything else is close: a sliver's
// own narrow height, or a vertex of one face close to the other face away from
// the contact (a thin cap next to its neighbour). The pair's closeness is the
// smaller of 1/aspect of either face and the distance of each non-shared vertex
// from the other face over the larger diameter. Measured per pair against the
// adaptive path on the Speaker2 LF mesh, these orders keep the pair error at or
// below about 1e-4 (typically 1e-6); closer pairs use the adaptive path, which
// grades towards every contact and near feature.
private func bmDuffyOrder(closeness: Double) -> Int? {
    if closeness >= 0.6 { return 5 }
    if closeness >= 0.4 { return 6 }
    if closeness >= 0.3 { return 8 }
    if closeness >= 0.15 { return 10 }
    if closeness >= 0.08 { return 16 }
    return nil
}

private func bmCloseness(_ a: BMFace, _ b: BMFace, shared: [(Int, Int)]) -> Double {
    var closeness = min(1/a.aspect, 1/b.aspect)
    let scale = max(a.diameter, b.diameter)
    for i in 0..<3 where !shared.contains(where: { $0.0 == i }) {
        let p = a.vertex(i)
        closeness = min(closeness, norm3(p-bmClosestPointOnTriangle(p, b.v0, b.v1, b.v2))/scale)
    }
    for j in 0..<3 where !shared.contains(where: { $0.1 == j }) {
        let p = b.vertex(j)
        closeness = min(closeness, norm3(p-bmClosestPointOnTriangle(p, a.v0, a.v1, a.v2))/scale)
    }
    return closeness
}

// The fold test (docs/near-field-moments.md, section 3). Closeness sees
// vertices only, so a touching pair can pass it while the faces' interiors
// fold onto each other (a fin) or a skewed contact meets at a right angle;
// no fixed Duffy order resolves those.
// - Vertex contact: either face's far edge (opposite the shared vertex)
//   within bmStaticCloseness of the other face, over the larger diameter.
// - Edge contact: the half-planes about the shared edge (from each face's
//   free vertex, perpendicular to the edge) open below a right angle, or at
//   one with closeness below bmRightAngleSkew.
private func bmFolds(_ a: BMFace, _ b: BMFace, shared: [(Int, Int)],
                     closeness: Double) -> Bool {
    if shared.count == 1 {
        let i = shared[0].0, j = shared[0].1
        let scale = max(a.diameter, b.diameter)
        let fold = min(
            bmSegmentTriangleDistance(a.vertex((i+1)%3), a.vertex((i+2)%3), b.v0, b.v1, b.v2),
            bmSegmentTriangleDistance(b.vertex((j+1)%3), b.vertex((j+2)%3), a.v0, a.v1, a.v2))
        return fold/scale < bmStaticCloseness
    }
    if shared.count == 2 {
        let origin = a.vertex(shared[0].0)
        let edge = a.vertex(shared[1].0)-origin
        let edgeUnit = edge/norm3(edge)
        let freeA = a.vertex(3-shared[0].0-shared[1].0)-origin
        let freeB = b.vertex(3-shared[0].1-shared[1].1)-origin
        let pa = freeA-dot3(freeA, edgeUnit)*edgeUnit
        let pb = freeB-dot3(freeB, edgeUnit)*edgeUnit
        let opening = min(max(dot3(pa, pb)/(norm3(pa)*norm3(pb)), -1), 1)
        return opening > bmRightAngleTolerance
            || (opening > -bmRightAngleTolerance && closeness < bmRightAngleSkew)
    }
    return false
}

// The Duffy order for a singular pair, or 0 for the adaptive path (also when
// the vertices shared by index do not coincide exactly, e.g. a seam vertex a
// little off the symmetry plane), and whether it is tier 1 (closeness below
// bmStaticCloseness, a band pair that folds, or no exactly shared vertex).
// The fold test moves pairs to tier 1 only; the Duffy order (a direct
// assembly, a complex band) stays the closeness order.
private func bmSingularClass(_ a: BMFace, _ b: BMFace) -> (order: Int, tier1: Bool) {
    let shared = bmSharedVertices(a, b)
    if shared.isEmpty { return (0, true) }
    let closeness = bmCloseness(a, b, shared: shared)
    let tier1 = closeness < bmStaticCloseness
        || (closeness < bmBandCloseness && bmFolds(a, b, shared: shared, closeness: closeness))
    return (bmDuffyOrder(closeness: closeness) ?? 0, tier1)
}
// Grading towards a contact stops at this fraction of the smaller face
// height (see BMPairGeometry.floor).
private let bmSingularFloor = 1.0e-4

@inline(__always) private func bmSame(_ a: V3, _ b: V3) -> Bool {
    a.x == b.x && a.y == b.y && a.z == b.z
}

private func bmSharedVertices(_ a: BMFace, _ b: BMFace) -> [(Int, Int)] {
    var shared: [(Int, Int)] = []
    for i in 0..<3 {
        for j in 0..<3 where bmSame(a.vertex(i), b.vertex(j)) {
            shared.append((i, j))
        }
    }
    return shared
}

private func bmDuffyPair(_ block: inout BMBlock, _ a: BMFace, _ b: BMFace,
                         shared: [(Int, Int)], order: Int, _ pc: BMPairConstants) {
    let kind = shared.count >= 3 ? 1 : (shared.count == 2 ? 2 : 3)
    var source = b
    if kind == 1 {
        // The coincident rule needs the same vertex order on both sides.
        let order = (0..<3).map { i in shared.first { $0.0 == i }!.1 }
        source = bmPiece(b, b.vertex(order[0]), b.vertex(order[1]), b.vertex(order[2]),
                         b.map(order[0]), b.map(order[1]), b.map(order[2]))
    }
    let rule = bmDuffyRuleTable[order]![kind-1]
    let testLocal1 = kind == 1 ? 0 : shared[0].0
    let trialLocal1 = kind == 1 ? 0 : shared[0].1
    let testLocal2 = kind == 2 ? shared[1].0 : 0
    let trialLocal2 = kind == 2 ? shared[1].1 : 0
    let jac = a.jacobian*source.jacobian
    for index in rule.w.indices {
        let t = bmRemapSingular(rule.tx[index], rule.ty[index], kind: kind,
                                local1: testLocal1, local2: testLocal2)
        let u = bmRemapSingular(rule.sx[index], rule.sy[index], kind: kind,
                                local1: trialLocal1, local2: trialLocal2)
        block.addPoint(delta: source.point(u.0, u.1)-a.point(t.0, t.1),
                       sourceBasis: source.parentBasis(V4(1-u.0-u.1, u.0, u.1, 0)),
                       testBasis: a.parentBasis(V4(1-t.0-t.1, t.0, t.1, 0)),
                       weight: jac*rule.w[index], pc)
    }
}

// Duffy rule of the given order, or the adaptive path for order 0.
private func bmSingularPair(
    _ block: inout BMBlock, _ a: BMFace, _ b: BMFace, order: Int,
    _ pc: BMPairConstants, _ settings: BMQuadratureSettings
) {
    if order > 0 {
        bmDuffyPair(&block, a, b, shared: bmSharedVertices(a, b), order: order, pc)
        return
    }
    let geometry = bmPairGeometry(test: a, source: b,
                                  floor: bmSingularFloor*min(a.height, b.height))
    bmOuter(&block, test: a, source: b, geometry: geometry,
            polygon: [V4(1, 0, 0, 0), V4(0, 1, 0, 0), V4(0, 0, 1, 0)], depth: 0, pc, settings)
}

// MARK: - Frequency-independent cache

fileprivate struct BMNearPair {
    let test: Int
    let trial: Int
    let slot: Int
    // Face separation over the test face diameter.
    let ratio: Double
    // Separation below bmStaticSeparation of the larger face diameter.
    let tier1: Bool
    // Separation below bmExactInnerSeparation of the larger face diameter.
    let exactInner: Bool
}

// A pair sharing no vertex: its separation, the separation over the test
// diameter (the pre-split depth and scheduling), whether it is tier 1 and
// whether a real band takes exact inner integrals for it, or nil when the
// faces are degenerate (closer than bmDegenerateSeparationRatio of their size).
private func bmNearClass(_ t: BMFace, _ s: BMFace)
    -> (separation: Double, ratio: Double, tier1: Bool, exactInner: Bool)? {
    let scale = max(t.diameter, s.diameter)
    let separation = bmTriangleDistance(t, s)
    if separation <= bmDegenerateSeparationRatio*scale { return nil }
    return (separation, separation/t.diameter, separation < bmStaticSeparation*scale,
            separation < bmExactInnerSeparation*scale)
}

// How a unit is integrated: a singular pair by its Duffy order (0: the
// adaptive path), or one outer piece of a near pair's test face.
fileprivate enum BMUnitPath {
    case singular(order: Int)
    case near(b0: V4, b1: V4, b2: V4)
}

// The pieces a near pair's test face is cut into up front (barycentric
// corners), so one thin-wall pair is shared by several threads. This only
// refines: the adaptive recursion goes on from each piece with the same
// criterion.
private func bmNearPieces(ratio: Double) -> [(V4, V4, V4)] {
    let depth = ratio < 0.02 ? 2 : (ratio < 0.1 ? 1 : 0)
    var pieces = [(V4(1, 0, 0, 0), V4(0, 1, 0, 0), V4(0, 0, 1, 0))]
    for _ in 0..<depth {
        pieces = pieces.flatMap { (b0, b1, b2) -> [(V4, V4, V4)] in
            let m01 = 0.5*(b0+b1), m12 = 0.5*(b1+b2), m20 = 0.5*(b2+b0)
            return [(b0, m01, m20), (m01, b1, m12), (m20, m12, b2), (m01, m12, m20)]
        }
    }
    return pieces
}

// The CPU work is a list of units: singular pairs 0..<singularPairs.count,
// then near items. Both the per-frequency assembly and the moment pass
// integrate the same units with the same rules.
final class BurtonMillerGeometryCache {
    let masks: [Int]
    fileprivate let faces: [[BMFace]]
    let singularPairs: [DuffyPair]
    let singularSlots: [Int]
    let singularOrders: [Int]
    // Tier 1 (bmStaticSeparation, bmStaticCloseness, bmFolds): a real band's moment
    // pass integrates these units with exact static inner integrals.
    let unitTier1: [Bool]
    let tier1Units: Int
    // Units a real band integrates with exact inner integrals: tier 1, and
    // near units below bmExactInnerSeparation.
    let unitExactInner: [Bool]
    let exactInnerUnits: Int
    fileprivate let nearPairs: [BMNearPair]
    fileprivate let nearItems: [BMNearItem]
    // Units by estimated cost, largest first: the dynamic scheduler then
    // starts the slow pairs first instead of ending on one of them.
    let workOrder: [Int]
    // The same for a real band's moment pass, where exact-inner units cost
    // differently (bmEstimatedCost(exactInner:)).
    let realBandWorkOrder: [Int]
    // Largest vertex distance of each unit's pair: |y - x| never exceeds it.
    let unitReach: [Double]
    let excluded: MTLBuffer
    let maskSlots: MTLBuffer
    let buildSeconds: Double
    let nearListSeconds: Double
    let minimumNearRatio: Double

    var unitCount: Int { singularPairs.count+nearItems.count }
    // Singular pairs on the adaptive path (slivers, close caps).
    var gradedSingularPairs: Int { singularOrders.reduce(0) { $0+($1 == 0 ? 1 : 0) } }

    fileprivate init(masks: [Int], faces: [[BMFace]], singularPairs: [DuffyPair],
                     singularSlots: [Int], singularOrders: [Int], unitTier1: [Bool],
                     unitExactInner: [Bool],
                     nearPairs: [BMNearPair],
                     nearItems: [BMNearItem], workOrder: [Int], realBandWorkOrder: [Int],
                     unitReach: [Double],
                     excluded: MTLBuffer, maskSlots: MTLBuffer, buildSeconds: Double,
                     nearListSeconds: Double, minimumNearRatio: Double) {
        self.masks = masks; self.faces = faces
        self.singularPairs = singularPairs; self.singularSlots = singularSlots
        self.singularOrders = singularOrders
        self.unitTier1 = unitTier1
        self.tier1Units = unitTier1.reduce(0) { $0+($1 ? 1 : 0) }
        self.unitExactInner = unitExactInner
        self.exactInnerUnits = unitExactInner.reduce(0) { $0+($1 ? 1 : 0) }
        self.nearPairs = nearPairs; self.nearItems = nearItems
        self.workOrder = workOrder; self.realBandWorkOrder = realBandWorkOrder
        self.unitReach = unitReach
        self.excluded = excluded; self.maskSlots = maskSlots
        self.buildSeconds = buildSeconds; self.nearListSeconds = nearListSeconds
        self.minimumNearRatio = minimumNearRatio
    }

    // Test and source face of a unit.
    fileprivate func unitFaces(_ unit: Int) -> (test: BMFace, source: BMFace) {
        let ns = singularPairs.count
        if unit < ns {
            let pair = singularPairs[unit]
            return (faces[0][pair.test], faces[singularSlots[unit]][pair.trial])
        }
        let pair = nearPairs[nearItems[unit-ns].pair]
        return (faces[0][pair.test], faces[pair.slot][pair.trial])
    }

    // Whether a band about k0 integrates the unit with exact inner integrals.
    func exactInner(_ unit: Int, k0: Double) -> Bool {
        k0 == 0 && unitExactInner[unit]
    }

    fileprivate func unitPath(_ unit: Int) -> BMUnitPath {
        let ns = singularPairs.count
        if unit < ns { return .singular(order: singularOrders[unit]) }
        let item = nearItems[unit-ns]
        return .near(b0: item.b0, b1: item.b1, b2: item.b2)
    }
}

private final class BMFailure: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var message: String?
    func record(_ text: String) {
        lock.lock()
        if message == nil { message = text }
        lock.unlock()
    }
}

private func bmMaximumVertexDistance(_ a: BMFace, _ b: BMFace) -> Double {
    var distance = 0.0
    for i in 0..<3 {
        for j in 0..<3 { distance = max(distance, norm3(a.vertex(i)-b.vertex(j))) }
    }
    return distance
}

// Relative cost of a unit, for scheduling only: Duffy points per pair, the
// measured evaluation counts of the adaptive path by separation ratio (the
// 261127 speed-up histogram), divided among a pair's items.
private func bmEstimatedCost(singularOrder: Int) -> Double {
    singularOrder > 0 ? 6*pow(Double(singularOrder), 4) : 1.0e6
}

private func bmEstimatedCost(nearRatio ratio: Double, items: Int) -> Double {
    4.0e3*pow(0.5/max(ratio, 1.0e-3), 2.5)/Double(items)
}

// A unit with exact inner integrals in a real band: a tier-1 touching pair
// runs the graded outer rule (costed like the adaptive path), a near unit
// about a tenth of its quadrature cost (measured 4.5-15x faster per pair).
private func bmEstimatedCost(exactInner cost: Double, singular: Bool) -> Double {
    singular ? bmEstimatedCost(singularOrder: 0) : 0.1*cost
}

func buildBurtonMillerGeometryCache(
    geom: Geometry, context: ResidentMetalContext
) throws -> BurtonMillerGeometryCache {
    let start = CFAbsoluteTimeGetCurrent()
    let masks = [0]+symmetryImageMasks(geom.symmetryPlane)
    var slotOfMask = [Int](repeating: -1, count: 8)
    for (slot, mask) in masks.enumerated() { slotOfMask[mask] = slot }
    let m = geom.nTriangles
    let faces = masks.map { mask in (0..<m).map { bmFace(geom, $0, mask) } }

    // Reflections are isometries: (a, b) and (0, a^b) give the same block,
    // so only original test faces are integrated and weighted by the image
    // count, which is also the GPU row weight.
    let singularPairs = context.pairList.pairs.filter { $0.testImageMask == 0 }
    if singularPairs.count*masks.count != context.pairList.pairs.count {
        try fail("burton_miller singular image pairs are not closed under reflection")
    }
    let singularSlots = singularPairs.map { slotOfMask[$0.trialImageMask] }
    var singularClasses = [(order: Int, tier1: Bool)](repeating: (0, false),
                                                       count: singularPairs.count)
    singularClasses.withUnsafeMutableBufferPointer { output in
        bmParallel(count: singularPairs.count, chunk: 256) { index in
            let pair = singularPairs[index]
            output[index] = bmSingularClass(faces[0][pair.test],
                                            faces[singularSlots[index]][pair.trial])
        }
    }
    let singularOrders = singularClasses.map { $0.order }

    let nearStart = CFAbsoluteTimeGetCurrent()
    let nearList = try buildNearPairList(geom: geom, threshold: 1.5, originalTestOnly: true)
    let nearListSeconds = CFAbsoluteTimeGetCurrent()-nearStart

    let failure = BMFailure()
    var nearPairs = [BMNearPair](
        repeating: BMNearPair(test: 0, trial: 0, slot: 0, ratio: 0, tier1: false,
                              exactInner: false),
        count: nearList.pairs.count
    )
    nearPairs.withUnsafeMutableBufferPointer { output in
        let count = nearList.pairs.count
        let chunk = 512
        DispatchQueue.concurrentPerform(iterations: (count+chunk-1)/chunk) { part in
            for index in (part*chunk)..<min(count, (part+1)*chunk) {
                let pair = nearList.pairs[index]
                let slot = slotOfMask[pair.trialImageMask]
                let t = faces[0][pair.test]
                let s = faces[slot][pair.trial]
                guard let near = bmNearClass(t, s) else {
                    failure.record(
                        "burton_miller refuses faces \(pair.test) and \(pair.trial)"
                            + (pair.trialImageMask == 0 ? "" : " (image \(pair.trialImageMask))")
                            + ": they share no vertex but are \(bmTriangleDistance(t, s)) m apart, "
                            + "below \(bmDegenerateSeparationRatio) of their size; the surface "
                            + "touches, intersects or coincides with itself"
                    )
                    continue
                }
                output[index] = BMNearPair(
                    test: pair.test, trial: pair.trial, slot: slot, ratio: near.ratio,
                    tier1: near.tier1, exactInner: near.exactInner
                )
            }
        }
    }
    if let message = failure.message { try fail(message) }

    // Split close pairs into pieces up front (bmNearPieces).
    var nearItems: [BMNearItem] = []
    nearItems.reserveCapacity(nearPairs.count+nearPairs.count/8)
    var itemCounts: [Int] = []
    itemCounts.reserveCapacity(nearPairs.count)
    var minimumRatio = Double.infinity
    for (index, pair) in nearPairs.enumerated() {
        minimumRatio = min(minimumRatio, pair.ratio)
        let pieces = bmNearPieces(ratio: pair.ratio)
        for (b0, b1, b2) in pieces {
            nearItems.append(BMNearItem(pair: index, b0: b0, b1: b1, b2: b2))
        }
        itemCounts.append(pieces.count)
    }

    let ns = singularPairs.count
    var unitReach = [Double](repeating: 0, count: ns+nearItems.count)
    var unitCost = [Double](repeating: 0, count: ns+nearItems.count)
    for index in 0..<ns {
        let pair = singularPairs[index]
        unitReach[index] = bmMaximumVertexDistance(faces[0][pair.test],
                                                   faces[singularSlots[index]][pair.trial])
        unitCost[index] = bmEstimatedCost(singularOrder: singularOrders[index])
    }
    let pairReach = nearPairs.map { bmMaximumVertexDistance(faces[0][$0.test], faces[$0.slot][$0.trial]) }
    for (index, item) in nearItems.enumerated() {
        unitReach[ns+index] = pairReach[item.pair]
        unitCost[ns+index] = bmEstimatedCost(nearRatio: nearPairs[item.pair].ratio,
                                             items: itemCounts[item.pair])
    }
    let workOrder = unitCost.indices.sorted { unitCost[$0] > unitCost[$1] }
    let unitTier1 = singularClasses.map { $0.tier1 }+nearItems.map { nearPairs[$0.pair].tier1 }
    let unitExactInner = singularClasses.map { $0.tier1 }
        + nearItems.map { nearPairs[$0.pair].exactInner }
    let realBandCost = unitCost.indices.map { unit in
        unitExactInner[unit]
            ? bmEstimatedCost(exactInner: unitCost[unit], singular: unit < ns) : unitCost[unit]
    }
    let realBandWorkOrder = realBandCost.indices.sorted { realBandCost[$0] > realBandCost[$1] }

    let wordCount = max(1, (masks.count*m*m+31)/32)
    var bits = [UInt32](repeating: 0, count: wordCount)
    func exclude(_ slot: Int, _ test: Int, _ trial: Int) {
        let index = (slot*m+test)*m+trial
        bits[index >> 5] |= UInt32(1) << UInt32(index & 31)
    }
    for (pair, slot) in zip(singularPairs, singularSlots) { exclude(slot, pair.test, pair.trial) }
    for pair in nearPairs { exclude(pair.slot, pair.test, pair.trial) }
    let excluded = try makeBuffer(context.device, bits, label: "bm_excluded_pairs")
    let maskSlots = try makeBuffer(context.device, slotOfMask.map { Int32($0) },
                                   label: "bm_mask_slots")
    return BurtonMillerGeometryCache(
        masks: masks, faces: faces, singularPairs: singularPairs,
        singularSlots: singularSlots, singularOrders: singularOrders,
        unitTier1: unitTier1, unitExactInner: unitExactInner,
        nearPairs: nearPairs, nearItems: nearItems,
        workOrder: workOrder, realBandWorkOrder: realBandWorkOrder, unitReach: unitReach,
        excluded: excluded, maskSlots: maskSlots,
        buildSeconds: CFAbsoluteTimeGetCurrent()-start,
        nearListSeconds: nearListSeconds,
        minimumNearRatio: nearPairs.isEmpty ? 0 : minimumRatio
    )
}

private func bmParallel(count: Int, chunk: Int, _ body: (Int) -> Void) {
    if count == 0 { return }
    DispatchQueue.concurrentPerform(iterations: (count+chunk-1)/chunk) { part in
        for index in (part*chunk)..<min(count, (part+1)*chunk) { body(index) }
    }
}

// Integrate one unit into `block`: values, or moments when the block has a
// sink. A sink with exact inner integrals takes the adaptive outer rule over
// the whole unit (a tier-1 singular pair: no Duffy rule), with the static
// tolerance and contact floor for a tier-1 unit.
private func bmIntegrateUnit(
    _ block: inout BMBlock, path: BMUnitPath,
    test: BMFace, source: BMFace, _ pc: BMPairConstants, _ settings: BMQuadratureSettings
) {
    let statics = block.sink?.statics != nil
    let tier1 = block.sink?.statics?.pointee.tier1 ?? false
    let polygon: [V4]
    switch path {
    case .singular(let order):
        if !statics {
            bmSingularPair(&block, test, source, order: order, pc, settings)
            return
        }
        polygon = [V4(1, 0, 0, 0), V4(0, 1, 0, 0), V4(0, 0, 1, 0)]
    case .near(let b0, let b1, let b2):
        polygon = [b0, b1, b2]
    }
    let floor = tier1 ? bmStaticFloor : bmSingularFloor
    let geometry = bmPairGeometry(test: test, source: source,
                                  floor: floor*min(test.height, source.height))
    bmOuter(&block, test: test, source: source, geometry: geometry,
            polygon: polygon, depth: 0, pc, tier1 ? .statics : settings)
}

// Every unit's finished block at k, integrated directly. Orders follow
// orderK (k itself in a direct assembly).
private func bmDirectBlocks(
    _ cache: BurtonMillerGeometryCache, k: Double, orderK: Double
) -> [BMBlock] {
    let settings = BMQuadratureSettings.standard
    var blocks = [BMBlock](repeating: BMBlock(), count: cache.unitCount)
    blocks.withUnsafeMutableBufferPointer { output in
        bmParallel(count: cache.unitCount, chunk: 1) { index in
            let unit = cache.workOrder[index]
            let (test, source) = cache.unitFaces(unit)
            let pc = BMPairConstants(test, source, k: k, orderK: orderK)
            var block = BMBlock()
            bmIntegrateUnit(&block, path: cache.unitPath(unit), test: test, source: source,
                            pc, settings)
            block.finish(pc)
            output[unit] = block
        }
    }
    return blocks
}

// MARK: - Taylor moments
//
// Every term of a Burton-Miller pair block is exp(ikr) times a factor that
// does not depend on k. Expanding exp(ikr) = exp(ik0 r) sum_n (i(k-k0)r)^n/n!
// about a band centre k0 turns each block into a short sum of moments, the
// integrals of exp(ik0 r) r^(n-1) and r^(n-3) (times the projections and
// bases), which the unchanged adaptive and Duffy rules integrate once, with
// the orders of the band's top frequency. Every frequency of the band then
// rebuilds its blocks from them (bmContractMoments) without any quadrature.
// The low band uses k0 = 0, where the moments are real.
//
// Per unit and term, 21 doubles per component (real; real and imaginary in a
// complex band): the 3x3 block of r^(n-3) (y-x).n_y phi psi, the 3 RHS
// moments of r^(n-3) (x-y).n_x phi, and the 3x3 block of r^(n-1) phi psi.
// The RHS moments of r^(n-1) phi and the moment of r^(n-1) (used by the
// curl term) are its row sums and total, since the P1 bases sum to one, so
// they are not stored. Spelled out, that is the 25-moment schema with those
// 4 derived.

// The first omitted term is below this, relative to the static term, at
// every point of the unit. Far below the float32 matrix.
private let bmMomentTolerance = 1.0e-9
// A band spans at most this (k - k0) times the largest unit reach: about 30
// terms, and series cancellation of exp(6) x 1e-16, far below the tolerance.
private let bmMomentBandLimit = 6.0
private let bmMomentMaximumTerms = 60
private let bmMomentStride = 21

// The number of terms for a unit with x = max|k - k0| * reach: the smallest
// N > x for which the omitted tail is below bmMomentTolerance. The dG/dr
// family's tail sum_{n>=N} (n-1) x^n/n! is at most x^N/(N-1)!/(1-x/N); in a
// complex band the expansion of i k0 r exp(...) adds x^(N-1)/(N-1)!/(1-x/N)
// relative to its own size, so a complex band can need one term more.
func burtonMillerMomentTermCount(_ x: Double, complex: Bool) -> Int {
    var n = 1
    var power = 1.0  // x^(n-1)/(n-1)!
    while n < bmMomentMaximumTerms {
        if Double(n) > x {
            let lead = complex ? max(x, 1)*power : x*power
            if lead/(1-x/Double(n)) <= bmMomentTolerance { return n }
        }
        power *= x/Double(n)
        n += 1
    }
    return bmMomentMaximumTerms
}

// The moment pass costs about this many direct frequencies of the band's top
// frequency, as a function of the mean terms times components per unit; a
// band with fewer frequencies than that plus one is assembled directly.
// Measured (27 Nov 2026, M1 Max, release helper, AC power) as moment pass over
// one direct top frequency: S0 2.14 (14.4 terms), A 2.47 (17.1), B1 2.40
// (16.6), B2 2.37 (15.1), M2 2.47 (17.3), M3 1.40 (11.1). The rule is within
// about 10 % of these, and the extra frequency keeps marginal bands direct.
private func bmMomentBreakEven(meanTermComponents: Double) -> Double {
    1.0+0.08*meanTermComponents
}

fileprivate struct BMMomentBand {
    // Distinct wavenumbers served, ascending.
    let ks: [Double]
    // Cases (frequencies) served, counting repeats.
    let cases: Int
    // Expansion centre; 0 for real moments.
    let k0: Double
    // Terms per unit.
    let terms: [Int]
    let bytes: Int
    var useMoments: Bool
    // Why a band is assembled directly ("" when it uses moments).
    var reason: String

    var kOrder: Double { ks.last! }
    var components: Int { bmMomentComponents(k0: k0) }
    var meanTerms: Double {
        terms.isEmpty ? 0 : Double(terms.reduce(0, +))/Double(terms.count)
    }

    func report(_ cache: BurtonMillerGeometryCache) -> [String: Any] {
        [
            // Units integrated with exact inner integrals when the band uses
            // moments (none in a complex band or a direct one).
            "exact_inner_units": k0 == 0 && useMoments ? cache.exactInnerUnits : 0,
            "tier1_units": k0 == 0 && useMoments ? cache.tier1Units : 0,
            "k_min": ks.first!, "k_max": ks.last!, "k0": k0,
            "complex_moments": k0 != 0, "frequencies": cases,
            "uses_moments": useMoments, "direct_reason": reason,
            "mean_terms": meanTerms, "max_terms": terms.max() ?? 0,
            "store_bytes": bytes,
        ]
    }
}

private func bmMomentBand(
    ks: [Double], cases: Int, k0: Double, reach: [Double]
) -> BMMomentBand {
    let halfWidth = k0 == 0 ? ks.last! : max(ks.last!-k0, k0-ks.first!)
    let terms = reach.map { burtonMillerMomentTermCount(halfWidth*$0, complex: k0 != 0) }
    let bytes = terms.reduce(0, +)*bmMomentStride*bmMomentComponents(k0: k0)*MemoryLayout<Double>.size
    return BMMomentBand(ks: ks, cases: cases, k0: k0, terms: terms, bytes: bytes,
                        useMoments: true, reason: "")
}

// Split the batch's wavenumbers into bands and decide for each band whether
// the moment pass pays for itself.
private func bmPlanMomentBands(
    wavenumbers: [Double], cache: BurtonMillerGeometryCache, memoryLimitBytes: Int,
    everyBand: Bool
) -> [BMMomentBand] {
    var multiplicity: [Double: Int] = [:]
    // A k the batch refuses later never joins a band.
    for k in wavenumbers where k.isFinite && k > 0 { multiplicity[k, default: 0] += 1 }
    let distinct = multiplicity.keys.sorted()
    let reach = cache.unitReach
    let rMax = reach.max() ?? 0
    func cases(_ ks: [Double]) -> Int { ks.reduce(0) { $0+multiplicity[$1]! } }

    // The cheaper representation of one group: real moments about 0 when
    // the whole group is within the band limit of 0, or complex moments
    // about the group's centre.
    func band(_ ks: [Double]) -> BMMomentBand {
        let complex = bmMomentBand(ks: ks, cases: cases(ks), k0: 0.5*(ks.first!+ks.last!),
                                   reach: reach)
        if ks.last!*rMax > bmMomentBandLimit { return complex }
        let real = bmMomentBand(ks: ks, cases: cases(ks), k0: 0, reach: reach)
        return real.bytes <= complex.bytes ? real : complex
    }

    func decide(_ ks: [Double]) -> [BMMomentBand] {
        var b = band(ks)
        if cache.unitCount == 0 {
            b.useMoments = false; b.reason = "no_near_pairs"
            return [b]
        }
        if b.bytes > memoryLimitBytes {
            if ks.count > 1 {
                // Narrower bands need fewer terms.
                return decide(Array(ks[..<(ks.count/2)]))+decide(Array(ks[(ks.count/2)...]))
            }
            b.useMoments = false; b.reason = "memory"
            return [b]
        }
        let meanStored = b.meanTerms*Double(b.components)
        if !everyBand && Double(b.cases) < bmMomentBreakEven(meanTermComponents: meanStored)+1 {
            b.useMoments = false; b.reason = "few_frequencies"
        }
        return [b]
    }

    var bands: [BMMomentBand] = []
    var i = 0
    while i < distinct.count {
        var j = i+1
        while j < distinct.count && (distinct[j]-distinct[i])*rMax <= 2*bmMomentBandLimit { j += 1 }
        bands += decide(Array(distinct[i..<j]))
        i = j
    }
    return bands
}

// One unit's moments (terms x 21 doubles per component, see above) into
// `target`, integrated with the orders of kOrder. With real moments (k0 = 0)
// exactInner units take exact inner integrals (bmStaticSource), tier-1 ones
// with the static outer tolerance and floor;
// about any other centre exp(i k0 r) cannot be integrated that way and every
// unit keeps its quadrature path. Returns the kernel evaluations (exact inner
// evaluations count one each), outer leaves and depth-limited leaves.
private func bmUnitMoments(
    _ target: UnsafeMutablePointer<Double>, path: BMUnitPath, test: BMFace, source: BMFace,
    terms: Int, k0: Double, kOrder: Double, exactInner: Bool, tier1: Bool
) -> SIMD3<Int> {
    let slots = terms*bmMomentComponents(k0: k0)
    let inner = UnsafeMutablePointer<V4>.allocate(capacity: 2*slots)
    let sums = UnsafeMutablePointer<V4>.allocate(capacity: 6*slots)
    sums.initialize(repeating: V4(), count: 6*slots)
    var scratch: UnsafeMutablePointer<V4>? = nil
    var statics: UnsafeMutablePointer<BMStaticSink>? = nil
    defer {
        inner.deallocate(); sums.deallocate(); scratch?.deallocate(); statics?.deallocate()
    }
    let pc = BMPairConstants(test, source, k: kOrder)
    var sink = BMMomentSink(inner: inner, block: sums, terms: terms, k0: k0)
    // Tier 1 is a subset of exactInner.
    if k0 == 0 && exactInner {
        let count = bmStaticScratchCount(terms: terms)
        let pointer = UnsafeMutablePointer<V4>.allocate(capacity: count)
        pointer.initialize(repeating: V4(), count: count)
        scratch = pointer
        let unit = UnsafeMutablePointer<BMStaticSink>.allocate(capacity: 1)
        unit.initialize(to: BMStaticSink(face: BMStaticFace(source), scratch: pointer, tier1: tier1))
        statics = unit
        sink.statics = UnsafePointer(unit)
    }
    var block = BMBlock()
    block.sink = sink
    bmIntegrateUnit(&block, path: path, test: test, source: source, pc, .standard)
    // Pack C rows, the RHS moments (C.w) and G rows.
    var target = target
    for slot in 0..<slots {
        let c = sums+6*slot
        for row in 0..<3 {
            target[3*row] = c[row].x; target[3*row+1] = c[row].y
            target[3*row+2] = c[row].z
            target[9+row] = c[row].w
            target[12+3*row] = c[3+row].x; target[13+3*row] = c[3+row].y
            target[14+3*row] = c[3+row].z
        }
        target += bmMomentStride
    }
    return SIMD3(block.evaluations, block.leaves, block.depthLimited)
}

// One band's moments for every unit.
fileprivate final class BMMomentStore {
    let band: BMMomentBand
    // Start of each unit's moments, in doubles.
    let offsets: [Int]
    let data: UnsafeMutablePointer<Double>
    let buildSeconds: Double
    let evaluations: Int
    let leaves: Int
    let depthLimited: Int

    fileprivate init(band: BMMomentBand, cache: BurtonMillerGeometryCache) {
        let start = CFAbsoluteTimeGetCurrent()
        self.band = band
        let components = band.components
        var offsets = [Int](repeating: 0, count: band.terms.count+1)
        for (unit, terms) in band.terms.enumerated() {
            offsets[unit+1] = offsets[unit]+terms*bmMomentStride*components
        }
        let total = max(1, offsets.last!)
        let data = UnsafeMutablePointer<Double>.allocate(capacity: total)
        data.initialize(repeating: 0, count: total)
        self.offsets = offsets
        self.data = data
        let workOrder = band.k0 == 0 ? cache.realBandWorkOrder : cache.workOrder
        var counts = [SIMD3<Int>](repeating: SIMD3<Int>(), count: cache.unitCount)
        counts.withUnsafeMutableBufferPointer { output in
            bmParallel(count: cache.unitCount, chunk: 1) { index in
                let unit = workOrder[index]
                let (test, source) = cache.unitFaces(unit)
                output[unit] = bmUnitMoments(
                    data+offsets[unit], path: cache.unitPath(unit), test: test, source: source,
                    terms: band.terms[unit], k0: band.k0, kOrder: band.kOrder,
                    exactInner: cache.unitExactInner[unit], tier1: cache.unitTier1[unit]
                )
            }
        }
        let sum = counts.reduce(SIMD3<Int>(), &+)
        evaluations = sum[0]; leaves = sum[1]; depthLimited = sum[2]
        buildSeconds = CFAbsoluteTimeGetCurrent()-start
    }

    deinit { data.deallocate() }
}

// The block of one unit at k from its moments.
@inline(__always) private func bmContractUnit(
    _ moments: UnsafePointer<Double>, terms: Int, complex: Bool,
    alpha: UnsafePointer<SIMD2<Double>>, beta: UnsafePointer<SIMD2<Double>>,
    _ pc: BMPairConstants
) -> BMBlock {
    // Sum alpha_n G_n and beta_n C_n, real and imaginary parts, rows 0..2.
    var gRe0 = V4(), gRe1 = V4(), gRe2 = V4(), gIm0 = V4(), gIm1 = V4(), gIm2 = V4()
    var cRe0 = V4(), cRe1 = V4(), cRe2 = V4(), cIm0 = V4(), cIm1 = V4(), cIm2 = V4()
    @inline(__always) func c(_ p: UnsafePointer<Double>, _ row: Int) -> V4 {
        V4(p[3*row], p[3*row+1], p[3*row+2], p[9+row])
    }
    @inline(__always) func g(_ p: UnsafePointer<Double>, _ row: Int) -> V4 {
        V4(p[12+3*row], p[13+3*row], p[14+3*row], 0)
    }
    var p = moments
    for n in 0..<terms {
        let a = alpha[n], b = beta[n]
        let c0 = c(p, 0), c1 = c(p, 1), c2 = c(p, 2)
        let g0 = g(p, 0), g1 = g(p, 1), g2 = g(p, 2)
        gRe0 += a.x*g0; gRe1 += a.x*g1; gRe2 += a.x*g2
        gIm0 += a.y*g0; gIm1 += a.y*g1; gIm2 += a.y*g2
        cRe0 += b.x*c0; cRe1 += b.x*c1; cRe2 += b.x*c2
        cIm0 += b.y*c0; cIm1 += b.y*c1; cIm2 += b.y*c2
        p += bmMomentStride
        if complex {
            // (a.x + i a.y)(re + i im): the imaginary component.
            let ci0 = c(p, 0), ci1 = c(p, 1), ci2 = c(p, 2)
            let gi0 = g(p, 0), gi1 = g(p, 1), gi2 = g(p, 2)
            gRe0 -= a.y*gi0; gRe1 -= a.y*gi1; gRe2 -= a.y*gi2
            gIm0 += a.x*gi0; gIm1 += a.x*gi1; gIm2 += a.x*gi2
            cRe0 -= b.y*ci0; cRe1 -= b.y*ci1; cRe2 -= b.y*ci2
            cIm0 += b.x*ci0; cIm1 += b.x*ci1; cIm2 += b.x*ci2
            p += bmMomentStride
        }
    }
    // c = sum beta C + i k (n_x.n_y) sum alpha G; RHS = row sums of
    // sum alpha G (the G of each test basis) + (i/k) sum beta (C.w); the
    // curl term takes the total of sum alpha G (bmKernel, BMBlock.finish).
    var block = BMBlock()
    let kNP = pc.kNormalProduct
    let noW = V4(1, 1, 1, 0)
    block.mRe0 = (cRe0-kNP*gIm0)*noW; block.mRe1 = (cRe1-kNP*gIm1)*noW
    block.mRe2 = (cRe2-kNP*gIm2)*noW
    block.mIm0 = (cIm0+kNP*gRe0)*noW; block.mIm1 = (cIm1+kNP*gRe1)*noW
    block.mIm2 = (cIm2+kNP*gRe2)*noW
    let sRe = V4(gRe0.sum(), gRe1.sum(), gRe2.sum(), 0)
    let sIm = V4(gIm0.sum(), gIm1.sum(), gIm2.sum(), 0)
    block.rhsRe = sRe-pc.inverseK*V4(cIm0.w, cIm1.w, cIm2.w, 0)
    block.rhsIm = sIm+pc.inverseK*V4(cRe0.w, cRe1.w, cRe2.w, 0)
    block.gRe = sRe.sum(); block.gIm = sIm.sum()
    block.finish(pc)
    return block
}

// Every unit's finished block at k from the band's moments: with
// d = k - k0, alpha_n = (i d)^n/n! weights the r^(n-1) moments and
// beta_n = (n-1) alpha_n + i k0 alpha_(n-1) the r^(n-3) moments, from
// exp(ikr)(ikr-1) = exp(ik0 r) exp(i d r)(i d r + i k0 r - 1).
private func bmContractMoments(
    _ store: BMMomentStore, _ cache: BurtonMillerGeometryCache, k: Double
) -> [BMBlock] {
    let band = store.band
    let maxTerms = band.terms.max() ?? 0
    let d = k-band.k0
    var alpha = [SIMD2<Double>](repeating: SIMD2(), count: max(1, maxTerms))
    var beta = alpha
    alpha[0] = SIMD2(1, 0)
    beta[0] = SIMD2(-1, 0)
    if maxTerms > 1 {
        for n in 1..<maxTerms {
            let previous = alpha[n-1]
            let scale = d/Double(n)
            alpha[n] = SIMD2(-previous.y*scale, previous.x*scale)
            beta[n] = Double(n-1)*alpha[n]+SIMD2(-band.k0*previous.y, band.k0*previous.x)
        }
    }
    var blocks = [BMBlock](repeating: BMBlock(), count: cache.unitCount)
    let complex = band.k0 != 0
    alpha.withUnsafeBufferPointer { a in
        beta.withUnsafeBufferPointer { b in
            blocks.withUnsafeMutableBufferPointer { output in
                bmParallel(count: cache.unitCount, chunk: 256) { unit in
                    let (test, source) = cache.unitFaces(unit)
                    let pc = BMPairConstants(test, source, k: k)
                    output[unit] = bmContractUnit(
                        store.data+store.offsets[unit], terms: band.terms[unit],
                        complex: complex, alpha: a.baseAddress!, beta: b.baseAddress!, pc
                    )
                }
            }
        }
    }
    return blocks
}

/// The Burton-Miller wavenumbers of one batch. The near and singular pair
/// quadrature is integrated once per band of them as Taylor moments and
/// contracted at each frequency; a band too small to pay for its moment pass,
/// or too large for the memory limit even when split, is assembled directly.
final class BurtonMillerMomentSweep {
    let wavenumbers: [Double]
    let memoryLimitBytes: Int
    // Qualification only (check_burton_miller_moments): use moments in every
    // band that fits in memory, however few its frequencies.
    let everyBand: Bool
    fileprivate private(set) var bands: [BMMomentBand]? = nil
    private var planCache: ObjectIdentifier? = nil
    private var stores: [Int: BMMomentStore] = [:]
    private var remaining: [Int] = []
    // Bands whose store was freed early for memory; their remaining
    // frequencies are assembled directly instead of rebuilding the store.
    private var evicted: Set<Int> = []

    /// A quarter of physical memory unless the request names a limit.
    init(wavenumbers: [Float], memoryLimitBytes: Int? = nil, everyBand: Bool = false) {
        self.wavenumbers = wavenumbers.map { Double($0) }
        self.memoryLimitBytes = memoryLimitBytes
            ?? Int(min(ProcessInfo.processInfo.physicalMemory/4, UInt64(Int.max)))
        self.everyBand = everyBand
    }

    fileprivate func plan(_ cache: BurtonMillerGeometryCache) -> [BMMomentBand] {
        if let bands {
            // Terms and stores are per unit of the cache the plan was made for.
            precondition(planCache == ObjectIdentifier(cache),
                         "burton_miller moment plan used with another geometry cache")
            return bands
        }
        let planned = bmPlanMomentBands(wavenumbers: wavenumbers, cache: cache,
                                        memoryLimitBytes: memoryLimitBytes, everyBand: everyBand)
        bands = planned
        planCache = ObjectIdentifier(cache)
        remaining = planned.map { $0.cases }
        return planned
    }

    fileprivate func bandIndex(for k: Double, _ cache: BurtonMillerGeometryCache) -> Int? {
        plan(cache).firstIndex { $0.ks.contains(k) }
    }

    // Whether the band's next frequency is contracted from moments: the plan
    // says so and its store was not freed early.
    fileprivate func usesMoments(_ band: Int, _ cache: BurtonMillerGeometryCache) -> Bool {
        plan(cache)[band].useMoments && !evicted.contains(band)
    }

    fileprivate func wasEvicted(_ band: Int) -> Bool { evicted.contains(band) }

    // The band's store, built on first use. Stores of other bands still
    // waiting for frequencies (cases out of band order) are freed first when
    // keeping them would exceed the memory limit; such a band assembles its
    // remaining frequencies directly rather than rebuilding (no thrashing).
    fileprivate func store(_ band: Int, _ cache: BurtonMillerGeometryCache)
        -> (store: BMMomentStore, built: Bool) {
        if let existing = stores[band] { return (existing, false) }
        let bands = plan(cache)
        var live = stores.values.reduce(0) { $0+$1.band.bytes }
        for other in stores.keys.sorted() where live+bands[band].bytes > memoryLimitBytes {
            live -= stores[other]!.band.bytes
            stores[other] = nil
            evicted.insert(other)
        }
        let store = BMMomentStore(band: bands[band], cache: cache)
        stores[band] = store
        return (store, true)
    }

    // One of the band's frequencies is assembled; its store is freed after
    // the last.
    fileprivate func finished(_ band: Int) {
        remaining[band] -= 1
        if remaining[band] <= 0 { stores[band] = nil }
    }
}

// MARK: - Assembly

func assembleBurtonMillerMetal(
    geom: Geometry, neumann: [Complex32], k: Float,
    residentContext: ResidentMetalContext? = nil
) throws -> AssemblyRun {
    try assembleBurtonMillerMetal(
        geom: geom, neumanns: [neumann], k: k, residentContext: residentContext
    ).run
}

private func bmGeometryCache(
    geom: Geometry, context: ResidentMetalContext
) throws -> (cache: BurtonMillerGeometryCache, reused: Bool) {
    if let existing = context.burtonMillerCache { return (existing, true) }
    let cache = try buildBurtonMillerGeometryCache(geom: geom, context: context)
    context.burtonMillerCache = cache
    return (cache, false)
}

/// One Burton-Miller operator with one RHS per source column. The pair
/// coefficients of B do not depend on the drive, so every column reuses the
/// same GPU pass and the same float64 singular and near blocks. `run.arrays`
/// holds column 0; `extraRhs` holds columns 1... With `sweep`, the blocks
/// come from the sweep's moments when k's band uses them.
func assembleBurtonMillerMetal(
    geom: Geometry, neumanns: [[Complex32]], k: Float,
    residentContext: ResidentMetalContext? = nil,
    sweep: BurtonMillerMomentSweep? = nil
) throws -> (run: AssemblyRun, extraRhs: [(re: [Float], im: [Float])]) {
    if neumanns.isEmpty { try fail("burton_miller requires at least one source") }
    if !k.isFinite || k <= 0 { try fail("burton_miller requires positive real k") }
    if geom.apertureTag != nil {
        try fail("burton_miller does not support coupled infinite-baffle solves")
    }
    let start = CFAbsoluteTimeGetCurrent()
    let context: ResidentMetalContext
    if let residentContext {
        context = residentContext
    } else {
        context = try ResidentMetalContext(geom: geom)
    }
    let (cache, cacheReused) = try bmGeometryCache(geom: geom, context: context)
    let gpu = try context.beginBurtonMillerFarField(
        neumanns: neumanns, k: k, excluded: cache.excluded, maskSlots: cache.maskSlots
    )
    let kd = Double(k)

    // Near and singular blocks on the CPU while the GPU runs the far field.
    let cpuStart = CFAbsoluteTimeGetCurrent()
    let blocks: [BMBlock]
    var seconds: [String: Double] = [:]
    var moments: [String: Any] = ["used": false]
    var evaluations = 0, leaves = 0, depthLimited = 0
    if let sweep, let band = sweep.bandIndex(for: kd, cache), sweep.usesMoments(band, cache) {
        let (store, built) = sweep.store(band, cache)
        let contractStart = CFAbsoluteTimeGetCurrent()
        blocks = bmContractMoments(store, cache, k: kd)
        seconds["moment_build"] = built ? store.buildSeconds : 0.0
        seconds["moment_contract"] = CFAbsoluteTimeGetCurrent()-contractStart
        sweep.finished(band)
        moments = store.band.report(cache)
        moments["used"] = true
        moments["band"] = band
        moments["built_here"] = built
        if built {
            evaluations = store.evaluations
            leaves = store.leaves; depthLimited = store.depthLimited
        }
    } else {
        if let sweep, let band = sweep.bandIndex(for: kd, cache) {
            moments = sweep.plan(cache)[band].report(cache)
            moments["used"] = false
            moments["band"] = band
            if sweep.wasEvicted(band) {
                moments["direct_reason"] = "store_evicted"
                moments["exact_inner_units"] = 0
                moments["tier1_units"] = 0
            }
            sweep.finished(band)
        }
        blocks = bmDirectBlocks(cache, k: kd, orderK: kd)
        for block in blocks {
            evaluations += block.evaluations
            leaves += block.leaves; depthLimited += block.depthLimited
        }
        seconds["cpu_pairs"] = CFAbsoluteTimeGetCurrent()-cpuStart
    }

    let far = try context.finishBurtonMillerFarField(
        commandBuffer: gpu.commandBuffer, slot: gpu.slot,
        rhsRe: gpu.rhsRe, rhsIm: gpu.rhsIm, sourceCount: neumanns.count
    )
    let applyStart = CFAbsoluteTimeGetCurrent()
    let n = geom.p1DofCount
    var aRe = far.aRe
    var aIm = far.aIm
    var rhsRe = far.rhs.map { $0.re }
    var rhsIm = far.rhs.map { $0.im }
    let weight = Double(cache.masks.count)
    func apply(_ block: BMBlock, test: Int, trial: Int) {
        for i in 0..<3 {
            let row = geom.p1Dof(test, i)
            let rowRe = i == 0 ? block.mRe0 : (i == 1 ? block.mRe1 : block.mRe2)
            let rowIm = i == 0 ? block.mIm0 : (i == 1 ? block.mIm1 : block.mIm2)
            let bRe = block.rhsRe[i], bIm = block.rhsIm[i]
            for s in 0..<neumanns.count {
                let q = neumanns[s][trial]
                let qRe = Double(q.re), qIm = Double(q.im)
                rhsRe[s][row] = Float(Double(rhsRe[s][row])+weight*(bRe*qRe-bIm*qIm))
                rhsIm[s][row] = Float(Double(rhsIm[s][row])+weight*(bRe*qIm+bIm*qRe))
            }
            for j in 0..<3 {
                let index = row*n+geom.p1Dof(trial, j)
                aRe[index] = Float(Double(aRe[index])+weight*rowRe[j])
                aIm[index] = Float(Double(aIm[index])+weight*rowIm[j])
            }
        }
    }
    let ns = cache.singularPairs.count
    for (index, pair) in cache.singularPairs.enumerated() {
        apply(blocks[index], test: pair.test, trial: pair.trial)
    }
    var itemIndex = 0
    for (pairIndex, pair) in cache.nearPairs.enumerated() {
        var block = BMBlock()
        while itemIndex < cache.nearItems.count && cache.nearItems[itemIndex].pair == pairIndex {
            block.add(blocks[ns+itemIndex])
            itemIndex += 1
        }
        apply(block, test: pair.test, trial: pair.trial)
    }
    seconds["apply"] = CFAbsoluteTimeGetCurrent()-applyStart
    seconds["geometry_cache"] = cacheReused ? 0.0 : cache.buildSeconds
    seconds["near_pair_list"] = cacheReused ? 0.0 : cache.nearListSeconds
    seconds["gpu_far_field"] = far.gpuSeconds

    let arrays = AssemblyArrays(aRe: aRe, aIm: aIm, rhsRe: rhsRe[0], rhsIm: rhsIm[0])
    let extraRhs = (1..<neumanns.count).map { (re: rhsRe[$0], im: rhsIm[$0]) }
    let run = AssemblyRun(
        arrays: arrays, implementation: "swift_native_metal_fused_burton_miller",
        mode: "burton_miller", seconds: CFAbsoluteTimeGetCurrent()-start,
        parity: nil, duffyStats: nil, nearStats: nil,
        metalDispatch: [
            "regular": ["bm_pairs": gpu.dispatch],
            "bm_singular_pairs": cache.singularPairs.count,
            "bm_near_pairs": cache.nearPairs.count,
            "bm_near_items": cache.nearItems.count,
            "bm_image_weight": cache.masks.count,
            "bm_singular_graded_pairs": cache.gradedSingularPairs,
            "bm_near_min_separation_ratio": cache.minimumNearRatio,
            // Kernel evaluations, outer leaves and depth-limited leaves of
            // this frequency's integration (the moment pass when it ran
            // here, none for a contraction).
            "bm_cpu_kernel_evaluations": evaluations,
            "bm_outer_leaves": leaves,
            "bm_outer_depth_limited": depthLimited,
            "bm_geometry_cache_reused": cacheReused,
            "bm_moments": moments,
            "bm_seconds": seconds,
            "bm_source_columns": neumanns.count,
        ]
    )
    return (run, extraRhs)
}

// MARK: - Moment check (qualification)

/// For each requested k, the largest difference between the blocks rebuilt
/// from moments and the blocks integrated directly, relative to each unit's
/// largest entry: once with the same rules (orders of the band's top
/// frequency, so only the series truncation and rounding differ) and once
/// against the per-frequency direct assembly. Units with exact inner
/// integrals (unitExactInner, in a real band) have no same-rule direct
/// counterpart: they are left out of both figures and reported against the
/// direct assembly on their own. Plus the band plan and timings.
func checkBurtonMillerMoments(
    sessionManifestPath: String, payloadPath: String, resultPath: String
) throws {
    let geom = try readGeometry(sessionManifestPath)
    let payload = try loadJSON(payloadPath)
    if try requireString(payload, "schema") != schema {
        try fail("unsupported schema")
    }
    if try requireString(payload, "op") != "check_burton_miller_moments" {
        try fail("expected check_burton_miller_moments op")
    }
    guard let rawKs = payload["k_values"] as? [NSNumber], !rawKs.isEmpty else {
        try fail("check_burton_miller_moments requires non-empty k_values")
    }
    let ks = rawKs.map { Float($0.doubleValue) }
    if ks.contains(where: { !$0.isFinite || $0 <= 0 }) {
        try fail("check_burton_miller_moments requires positive finite k_values")
    }
    let limit = (payload["memory_limit_bytes"] as? NSNumber)?.intValue
    let everyBand = (payload["every_band"] as? Bool) ?? false
    let context = try ResidentMetalContext(geom: geom)
    let (cache, _) = try bmGeometryCache(geom: geom, context: context)
    let sweep = BurtonMillerMomentSweep(wavenumbers: ks, memoryLimitBytes: limit,
                                        everyBand: everyBand)
    let bands = sweep.plan(cache)

    func rows(_ b: BMBlock) -> [V4] {
        [b.mRe0, b.mRe1, b.mRe2, b.mIm0, b.mIm1, b.mIm2, b.rhsRe, b.rhsIm]
    }
    func largest(_ v: V4) -> Double { max(abs(v.x), abs(v.y), abs(v.z), abs(v.w)) }
    func deviation(_ a: [BMBlock], _ b: [BMBlock], where include: (Int) -> Bool = { _ in true })
        -> Double {
        var worst = 0.0
        for (unit, (x, y)) in zip(a, b).enumerated() where include(unit) {
            let reference = rows(y)
            var difference = 0.0, scale = 0.0
            for (u, v) in zip(rows(x), reference) {
                difference = max(difference, largest(u-v))
                scale = max(scale, largest(v))
            }
            if scale > 0 { worst = max(worst, difference/scale) }
        }
        return worst
    }

    var cases: [[String: Any]] = []
    for k in ks {
        let kd = Double(k)
        guard let index = sweep.bandIndex(for: kd, cache) else {
            try fail("internal error: k \(kd) has no band")
        }
        let band = bands[index]
        let useMoments = sweep.usesMoments(index, cache)
        var entry: [String: Any] = ["k": kd, "band": index, "uses_moments": useMoments]
        let directStart = CFAbsoluteTimeGetCurrent()
        let direct = bmDirectBlocks(cache, k: kd, orderK: kd)
        entry["direct_seconds"] = CFAbsoluteTimeGetCurrent()-directStart
        if useMoments {
            let (store, built) = sweep.store(index, cache)
            if built { entry["build_seconds"] = store.buildSeconds }
            let contractStart = CFAbsoluteTimeGetCurrent()
            let rebuilt = bmContractMoments(store, cache, k: kd)
            entry["contract_seconds"] = CFAbsoluteTimeGetCurrent()-contractStart
            let sameRule = kd == band.kOrder
                ? direct : bmDirectBlocks(cache, k: kd, orderK: band.kOrder)
            let exact = (0..<cache.unitCount).map { cache.exactInner($0, k0: band.k0) }
            entry["max_rel_same_rule"] = deviation(rebuilt, sameRule) { !exact[$0] }
            entry["max_rel_direct"] = deviation(rebuilt, direct) { !exact[$0] }
            entry["exact_inner_units"] = exact.reduce(0) { $0+($1 ? 1 : 0) }
            entry["max_rel_exact_direct"] = deviation(rebuilt, direct) { exact[$0] }
            sweep.finished(index)
        }
        cases.append(entry)
    }
    try writeJSON(resultPath, [
        "schema": schema,
        "op": "check_burton_miller_moments_result",
        "session_id": try requireString(payload, "session_id"),
        "units": cache.unitCount,
        "singular_pairs": cache.singularPairs.count,
        "near_items": cache.nearItems.count,
        "singular_graded_pairs": cache.gradedSingularPairs,
        "tier1_units": cache.tier1Units,
        "max_unit_reach": cache.unitReach.max() ?? 0,
        "memory_limit_bytes": sweep.memoryLimitBytes,
        "bands": bands.map { $0.report(cache) },
        "cases": cases,
    ])
}

// MARK: - Pair moments (qualification)

/// The real Taylor moments (about k0 = 0) of given triangle pairs, each
/// integrated as the moment pass integrates it in a real band: classified by
/// shared vertices, closeness and separation, a near pair cut into the same
/// pieces; path "exact_static" (tier 1: exact inner integrals, static outer
/// tolerance and floor), "exact_inner" (other separated pairs of the set P),
/// or the quadrature path ("adaptive", "duffy") of any other pair. Separated
/// pairs beyond the near list (centre distance 1.5 face sizes) take the GPU
/// rule in production; here they take the adaptive path. Production's seam
/// pairs (shared by index, not by coordinates) cannot be given: a pair here
/// is touching only when its vertices coincide. For the golden pair vectors of
/// docs/near-field-moments.md, section 5. Needs no session.
func burtonMillerPairMoments(payloadPath: String, resultPath: String) throws {
    let payload = try loadJSON(payloadPath)
    if try requireString(payload, "schema") != schema {
        try fail("unsupported schema")
    }
    if try requireString(payload, "op") != "burton_miller_pair_moments" {
        try fail("expected burton_miller_pair_moments op")
    }
    guard let terms = (payload["terms"] as? NSNumber)?.intValue,
          terms >= 1, terms <= bmMomentMaximumTerms else {
        try fail("burton_miller_pair_moments requires terms in 1...\(bmMomentMaximumTerms)")
    }
    guard let pairs = payload["pairs"] as? [[String: Any]], !pairs.isEmpty else {
        try fail("burton_miller_pair_moments requires non-empty pairs")
    }
    func vector(_ value: Any?, _ name: String) throws -> V3 {
        guard let v = value as? [NSNumber], v.count == 3 else {
            try fail("burton_miller_pair_moments: \(name) must hold 3 numbers")
        }
        let p = V3(v[0].doubleValue, v[1].doubleValue, v[2].doubleValue)
        if !(p.x.isFinite && p.y.isFinite && p.z.isFinite) {
            try fail("burton_miller_pair_moments: \(name) must be finite")
        }
        return p
    }
    func face(_ pair: [String: Any], _ name: String) throws -> BMFace {
        guard let corners = pair[name] as? [Any], corners.count == 3 else {
            try fail("burton_miller_pair_moments: \(name) must hold 3 vertices")
        }
        let v = try corners.map { try vector($0, name) }
        let f = bmFace(v[0], v[1], v[2], meshNormal: try vector(pair["\(name)_normal"], "\(name)_normal"),
                       orientation: 1)
        if !(f.jacobian > 0) { try fail("burton_miller_pair_moments: degenerate \(name) face") }
        return f
    }
    var results: [[String: Any]] = []
    for pair in pairs {
        let test = try face(pair, "test"), trial = try face(pair, "trial")
        guard let orderK = (pair["order_k"] as? NSNumber)?.doubleValue, orderK >= 0,
              orderK.isFinite else {
            try fail("burton_miller_pair_moments: order_k must be finite and non-negative")
        }
        let shared = bmSharedVertices(test, trial)
        var units: [BMUnitPath] = []
        var tier1: Bool, exactInner: Bool
        var entry: [String: Any] = [:]
        if shared.isEmpty {
            guard let near = bmNearClass(test, trial) else {
                try fail("burton_miller_pair_moments: faces share no vertex but touch")
            }
            tier1 = near.tier1
            exactInner = near.exactInner
            units = bmNearPieces(ratio: near.ratio).map { .near(b0: $0.0, b1: $0.1, b2: $0.2) }
            entry["separation"] = near.separation/max(test.diameter, trial.diameter)
            entry["path"] = tier1 ? "exact_static" : (exactInner ? "exact_inner" : "adaptive")
        } else {
            let singular = bmSingularClass(test, trial)
            tier1 = singular.tier1
            exactInner = tier1
            units = [.singular(order: singular.order)]
            entry["closeness"] = bmCloseness(test, trial, shared: shared)
            entry["path"] = tier1 ? "exact_static" : (singular.order > 0 ? "duffy" : "adaptive")
            entry["duffy_order"] = tier1 ? 0 : singular.order
        }
        let start = CFAbsoluteTimeGetCurrent()
        var moments = [Double](repeating: 0, count: terms*bmMomentStride)
        var unit = [Double](repeating: 0, count: terms*bmMomentStride)
        var counts = SIMD3<Int>()
        for path in units {
            unit.withUnsafeMutableBufferPointer { buffer in
                counts &+= bmUnitMoments(buffer.baseAddress!, path: path, test: test, source: trial,
                                         terms: terms, k0: 0, kOrder: orderK,
                                         exactInner: exactInner, tier1: tier1)
            }
            for i in moments.indices { moments[i] += unit[i] }
        }
        entry["tier1"] = tier1
        entry["moments"] = moments
        entry["evaluations"] = counts[0]
        entry["leaves"] = counts[1]
        entry["depth_limited"] = counts[2]
        entry["seconds"] = CFAbsoluteTimeGetCurrent()-start
        results.append(entry)
    }
    try writeJSON(resultPath, [
        "schema": schema,
        "op": "burton_miller_pair_moments_result",
        "terms": terms,
        "stride": bmMomentStride,
        "pairs": results,
    ])
}
