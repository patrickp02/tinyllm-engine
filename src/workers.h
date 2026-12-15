#pragma once
#include <atomic>
#include <algorithm>
#include <array>
#include <thread>

// Persistent, fixed-size team. The calling thread handles stripe zero.
// Projection jobs arrive only a few microseconds apart. Spin briefly for
// the next stripe, then park on the atomic while waiting for interactive input.
class Workers {
    enum State { idle, working, shutdown, parked };
    static constexpr unsigned spins = 65536;

    struct alignas(64) Slot {
        std::atomic<int> state{idle};
        void signal(State next) {
            if (state.exchange(next, std::memory_order_release) == parked) state.notify_one();
        }
        std::thread thread;
    };
    std::array<Slot, 4> slots;
    int count;
    void* work = nullptr;
    void (*invoke)(void*, int) = nullptr;

    void worker(int index) {
        auto& state = slots[index].state;
        for (;;) {
            for (unsigned n = 0; n < spins && state.load(std::memory_order_relaxed) == idle; ++n) {}
            int expected = idle;
            if (state.load(std::memory_order_relaxed) == idle &&
                state.compare_exchange_strong(expected, parked, std::memory_order_relaxed)) {
                state.wait(parked, std::memory_order_relaxed);
            }
            if (state.load(std::memory_order_acquire) == shutdown) return;
            invoke(work, index);
            state.store(idle, std::memory_order_release);
        }
    }
    void stop() {
        for (auto& slot : slots) {
            if (!slot.thread.joinable()) continue;
            slot.signal(shutdown);
            slot.thread.join();
        }
    }

public:
    explicit Workers(int size) : count(size) {
        try {
            for (int i = 1; i < count; ++i) slots[i].thread = std::thread(&Workers::worker, this, i);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Workers() { stop(); }

    template<typename Task>
    void each(int size, Task task) {
        if (size == 1) { task(0); return; }
        run(size, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) task(i);
        });
    }

    // Distribute coarse stripes dynamically during memory-bound decoding.
    // A worker finishing early can claim another stripe instead of waiting.
    template<typename Task>
    void distribute(int size, int chunk, Task task) {
        if (count == 1) { task(0, size); return; }
        alignas(64) std::atomic<int> next{0};
        run(count, [&](int, int) {
            for (;;) {
                int index = next.fetch_add(chunk, std::memory_order_relaxed);
                if (index >= size) break;
                task(index, std::min(index+chunk, size));
            }
        });
    }

    template<typename Task>
    void run(int tiles, Task task) {
        if (count == 1) {
            task(0, tiles);
            return;
        }
        auto stripe = [&](int i) { task(tiles*i/count, tiles*(i+1)/count); };
        work = &stripe;
        invoke = [](void* job, int i) { (*static_cast<decltype(stripe)*>(job))(i); };
        for (int i = 1; i < count; ++i) slots[i].signal(working);
        stripe(0);
        for (int i = 1; i < count; ++i) {
            unsigned n = 0;
            while (slots[i].state.load(std::memory_order_acquire) == working) {
                if (++n == spins) {
                    std::this_thread::yield();
                    n = 0;
                }
            }
        }
    }
};
