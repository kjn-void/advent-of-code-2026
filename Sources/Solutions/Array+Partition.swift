extension Array {
    /// Index of the first element satisfying `predicate`, for an array partitioned by it.
    func partitioningIndex(where predicate: (Element) -> Bool) -> Int {
        var low = 0
        var high = count

        while low < high {
            let mid = (low + high) / 2

            if predicate(self[mid]) {
                high = mid
            } else {
                low = mid + 1
            }
        }

        return low
    }
}
