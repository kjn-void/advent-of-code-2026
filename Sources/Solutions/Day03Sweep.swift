import simd

/// One part's squares grouped by size, smallest first (side in part 1, `dx² + dy²` in part 2): the
/// visualizer marks a whole size per step. Found on the CPU; the GPU only renders.
struct Day03Sweep {
    /// `(x, y, dx, dy)`: the edge from tree `p = (x, y)` to `p + v` that points right and not up.
    /// The other corners are `p + v + w` and `p + w`, with `w = (dy, -dx)`.
    let squares: [SIMD4<Int32>]
    /// Index of the first square of each size, plus `squares.count`: size `g` is
    /// `squares[groupStarts[g]..<groupStarts[g + 1]]`.
    let groupStarts: [Int]
    /// The size of each group: its side (part 1) or `dx² + dy²` (part 2).
    let groupSizes: [Int]
    /// The square of each group the close-up looks at: the one nearest the previous group's.
    let focus: [Int]
    /// For each tree, the indices (ascending) of the squares it is a corner of:
    /// `corners[offsets[t]..<offsets[t + 1]]`.
    let offsets: [UInt32]
    let corners: [UInt32]

    var groupCount: Int { groupSizes.count }

    init(
        squares unordered: [SIMD4<Int32>],
        rotated: Bool,
        trees: [SIMD2<Int32>],
        width: Int,
        height: Int
    ) {
        func size(_ s: SIMD4<Int32>) -> Int {
            rotated ? Int(s.z) * Int(s.z) + Int(s.w) * Int(s.w) : Int(s.z)
        }

        let squares = unordered.sorted { (size($0), $0.y, $0.x) < (size($1), $1.y, $1.x) }
        let sizes = squares.map(size)
        let groupStarts =
            sizes.indices.filter { $0 == 0 || sizes[$0] != sizes[$0 - 1] } + [sizes.count]

        self.squares = squares
        self.groupStarts = groupStarts
        groupSizes = groupStarts.dropLast().map { sizes[$0] }

        var focus: [Int] = []
        var previous = SIMD2<Float>(Float(width) / 2, Float(height) / 2)

        for group in 0..<groupStarts.count - 1 {
            let range = groupStarts[group]..<groupStarts[group + 1]

            let nearest = range.min {
                simd_distance(Self.center(squares[$0]), previous)
                    < simd_distance(Self.center(squares[$1]), previous)
            }!

            focus.append(nearest)
            previous = Self.center(squares[nearest])
        }

        self.focus = focus

        var treeAt: [Int: Int] = [:]

        for (index, tree) in trees.enumerated() {
            treeAt[Int(tree.y) * width + Int(tree.x)] = index
        }

        var perTree = [[UInt32]](repeating: [], count: trees.count)

        for (index, s) in squares.enumerated() {
            let p = SIMD2(s.x, s.y)
            let v = SIMD2(s.z, s.w)
            let w = SIMD2(s.w, -s.z)

            for corner in [p, p &+ v, p &+ v &+ w, p &+ w] {
                if let tree = treeAt[Int(corner.y) * width + Int(corner.x)] {
                    perTree[tree].append(UInt32(index))
                }
            }
        }

        offsets = perTree.reduce(into: [0]) { $0.append($0.last! + UInt32($1.count)) }
        corners = perTree.flatMap { $0 }
    }

    /// Center of square `s` on the map (x, z).
    static func center(_ s: SIMD4<Int32>) -> SIMD2<Float> {
        SIMD2(Float(s.x) + Float(s.z + s.w) / 2, Float(s.y) + Float(s.w - s.z) / 2)
    }

    /// Squares in group `group` and the one before it together (both are on screen at once).
    func pairCount(_ group: Int) -> Int {
        groupStarts[group + 1] - groupStarts[max(group - 1, 0)]
    }

    /// Every square on the map (any rotation), by trying each pair of trees as its edge that points
    /// right and not up, as `day03_all_squares` does.
    static func allSquares(
        trees: [SIMD2<Int32>],
        grid: [UInt8],
        width: Int,
        height: Int
    ) -> [SIMD4<Int32>] {
        func tree(_ c: SIMD2<Int32>) -> Bool {
            c.x >= 0 && c.y >= 0 && Int(c.x) < width && Int(c.y) < height
                && grid[Int(c.y) * width + Int(c.x)] != 0
        }

        var squares: [SIMD4<Int32>] = []

        for i in trees.indices {
            let p = trees[i]

            for q in trees[(i + 1)...] {
                let v = q &- p

                guard v.x > 0 else {
                    continue
                }

                let w = SIMD2(v.y, -v.x)

                if tree(q &+ w), tree(p &+ w) {
                    squares.append(SIMD4(p.x, p.y, v.x, v.y))
                }
            }
        }

        return squares
    }
}
