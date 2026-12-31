#pragma once

#include <algorithm>

namespace muse_lc_resident {

struct prefix_validity {
    int end = 0;
    int dirty_first = 0;
    int dirty_end = 0;

    void invalidate(int first, int stop) {
        first = std::max(0, first);
        stop = std::min(end, stop);
        if (first < stop) {
            dirty_first = dirty_first < dirty_end ? std::min(dirty_first, first) : first;
            dirty_end = std::max(dirty_end, stop);
        }
    }

    template<typename Upload>
    void prepare(int stop, Upload && upload) {
        if (dirty_first < dirty_end) {
            upload(dirty_first, dirty_end - dirty_first);
        }
        if (end < stop) {
            upload(end, stop - end);
            end = stop;
        }
        dirty_first = dirty_end = 0;
    }

    int clean_end() const {
        return dirty_first < dirty_end ? 0 : end;
    }
};

} // namespace muse_lc_resident
