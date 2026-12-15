#pragma once
#include <iomanip>
#include <ostream>
#ifdef __linux__
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#endif

// Measure all threads in this process, including synchronization overhead.
// Only sample at the boundaries of the same batches used for wall timing.
class BenchMetrics {
#ifdef __linux__
    double start = 0, seconds = 0;
    bool valid = true;

    double read_clock() {
        timespec ts{};
        if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) valid = false;
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }
#endif
public:
    void begin_batch() {
#ifdef __linux__
        start = read_clock();
#endif
    }

    void end_batch() {
#ifdef __linux__
        seconds += read_clock() - start;
#endif
    }

    void report(std::ostream& out, double decisions, double wall) const {
#ifdef __linux__
        // Sum across rounds for efficiency ratios. Do not divide median
        // throughput by mean CPU utilization.
        auto precision = out.precision();
        auto flags = out.flags();
        out << std::fixed << std::setprecision(4)
            << " timed_tokens=" << static_cast<long long>(decisions)
            << " wall_s=" << wall;
        if (valid && seconds > 0 && wall > 0) {
            double cores = seconds / wall;
            out << " cpu_s=" << seconds << " avg_cores=" << cores;
            long online = sysconf(_SC_NPROCESSORS_ONLN);
            if (online > 0)
                out << " online_cpus=" << online << " cpu_pct=" << 100 * cores / online;
            out << " tok_per_cpu_s=" << decisions / seconds;
        }
        rusage usage{};
        if (!getrusage(RUSAGE_SELF, &usage)) out << " peak_rss_mib=" << usage.ru_maxrss / 1024.0;
        out.flags(flags);
        out.precision(precision);
#else
        (void)out;
        (void)decisions;
        (void)wall;
#endif
    }
};
