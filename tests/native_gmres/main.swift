import Foundation

var observedFactors: [UInt] = []
var observedPivots: [UInt] = []
var observePointers = true
func recordCgetrsInputs(a: LapackCPtr, pivots: LapackIntPtr) {
    if observePointers {
        observedFactors.append(UInt(bitPattern: a))
        observedPivots.append(UInt(bitPattern: pivots))
    }
}

let scenario = CommandLine.arguments[1]
if scenario == "jacobi_reuse" {
    let n = 512, size = 64
    var aRe = [Float](repeating: 0, count: n * n)
    var aIm = aRe
    for i in 0..<n {
        for j in 0..<n {
            aRe[i * n + j] = i == j ? 4 : Float((i + j) % 7 - 3) * 0.001
            aIm[i * n + j] = Float((i - j) % 5) * 0.001
        }
    }
    let blocks = stride(from: 0, to: n, by: size).map { Array($0..<($0 + size)) }
    let jacobi = buildBlockJacobi(aReRowMajor: aRe, aImRowMajor: aIm, n: n, blocks: blocks)
    let factorAddresses = jacobi.factors.map { $0.withUnsafeBufferPointer { UInt(bitPattern: $0.baseAddress!) } }
    let pivotAddresses = jacobi.pivots.map { $0.withUnsafeBufferPointer { UInt(bitPattern: $0.baseAddress!) } }
    let factorBits = jacobi.factors.map { $0.flatMap { [$0.r.bitPattern, $0.i.bitPattern] } }
    // Encode scalars so the snapshot cannot alias memory passed through a raw
    // pointer, where Swift's copy-on-write protections do not apply.
    let pivotValues = jacobi.pivots.map { $0.map { String($0) } }
    // Each diagonal block is driven by its product with the known vector 1+i/2.
    var bRe = [Float](repeating: 0, count: n)
    var bIm = bRe
    for block in blocks {
        for i in block {
            for j in block {
                bRe[i] += aRe[i * n + j] - 0.5 * aIm[i * n + j]
                bIm[i] += 0.5 * aRe[i * n + j] + aIm[i * n + j]
            }
        }
    }
    let output = jacobi.apply(re: bRe, im: bIm)
    let factorReused = observedFactors == factorAddresses
    let pivotReused = observedPivots == pivotAddresses
    observePointers = false
    var samples: [Double] = []
    var checksum: Float = 0
    for _ in 0..<7 {
        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<200 {
            let answer = jacobi.apply(re: bRe, im: bIm)
            checksum += answer.re[0]
        }
        samples.append(CFAbsoluteTimeGetCurrent() - start)
    }
    let record: [String: Any] = [
        "factor_storage_reused": factorReused, "pivot_storage_reused": pivotReused,
        "factors_unchanged": factorBits == jacobi.factors.map { $0.flatMap { [$0.r.bitPattern, $0.i.bitPattern] } },
        "pivots_unchanged": pivotValues == jacobi.pivots.map { $0.map { String($0) } },
        "max_solution_error": zip(output.re, output.im).map { hypot(Double($0 - 1), Double($1 - 0.5)) }.max()!,
        "x_re_bits": output.re.map { $0.bitPattern }, "x_im_bits": output.im.map { $0.bitPattern },
        "seconds_per_200": samples, "median_seconds_per_200": samples.sorted()[3],
        "checksum": checksum,
    ]
    print(String(data: try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]), encoding: .utf8)!)
    exit(0)
}
let complexSystem = scenario == "complex_system" || scenario == "restarted_system"
let n = complexSystem ? 3 : 1
var aRe: [Float] = complexSystem ? [4, 1, 0, 1, 3, 0.5, 0, 0.5, 2] : [1]
let aIm: [Float] = complexSystem ? [0.25, -0.1, 0, 0, 0.5, 0, 0, 0, -0.25] : [0]
var bRe: [Float] = [1]
var bIm: [Float] = [0]
switch scenario {
case "nan_rhs": bRe = [.nan]
case "inf_rhs": bIm = [.infinity]
case "preconditioner_overflow": aRe = [1e-30]; bRe = [1e30]
case "preconditioner_underflow": aRe = [1e30]; bRe = [1e-30]
case "zero_rhs": bRe = [0]
default: break
}
let op = DenseComplexOperator(aRe: aRe, aIm: aIm, n: n)
if complexSystem {
    let rhs = op.apply(xRe: [1, -2, 0.5], xIm: [0.2, 0.1, -0.4])
    bRe = rhs.re
    bIm = rhs.im
}
let preconditioner = buildBlockJacobi(
    aReRowMajor: aRe, aImRowMajor: aIm, n: n, blocks: (0..<n).map { [$0] }
)
var operatorNorm = 0.0
for i in 0..<n {
    var row = 0.0
    for j in 0..<n { row += hypot(Double(aRe[i * n + j]), Double(aIm[i * n + j])) }
    operatorNorm = max(operatorNorm, row)
}
let result = gmresSolve(
    operatorA: op, operatorNormInf: operatorNorm, preconditioner: preconditioner,
    bRe: bRe, bIm: bIm, restart: scenario == "restarted_system" ? 2 : n,
    maxIterations: 100, tolerance: 1e-6
)
let record: [String: Any] = [
    "converged": result.converged,
    "iterations": result.iterations,
    "relative_residual": String(result.relativeResidual),
    "backward_error": String(result.backwardError),
    "x_re": result.xRe, "x_im": result.xIm,
    "x_re_bits": result.xRe.map { $0.bitPattern },
    "x_im_bits": result.xIm.map { $0.bitPattern },
    "b_re": bRe.map { String($0) }, "b_im": bIm.map { String($0) },
]
print(String(data: try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]), encoding: .utf8)!)
