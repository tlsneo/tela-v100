#pragma once

#include "core/check.h"

#include <cuda_runtime.h>

#include <utility>

namespace h3::gpu {

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    if (device < 0) return;
    int current = -1;
    CUDA_CHECK(cudaGetDevice(&current));
    if (current != device) {
      CUDA_CHECK(cudaSetDevice(device));
      previous_ = current;
    }
  }
  ~DeviceGuard() noexcept { if (previous_ >= 0) (void)cudaSetDevice(previous_); }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_ = -1;
};

class Stream {
 public:
  Stream() = default;
  explicit Stream(bool non_blocking, bool drain_on_destroy = false) : drain_(drain_on_destroy) {
    CUDA_CHECK(cudaGetDevice(&device_));
    if (non_blocking)
      CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    else
      CUDA_CHECK(cudaStreamCreate(&stream_));
  }
  ~Stream() noexcept { reset(); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&& o) noexcept
      : stream_(std::exchange(o.stream_, nullptr)), drain_(std::exchange(o.drain_, false)),
        device_(std::exchange(o.device_, -1)) {}
  Stream& operator=(Stream&& o) noexcept {
    if (this != &o) {
      reset();
      stream_ = std::exchange(o.stream_, nullptr);
      drain_ = std::exchange(o.drain_, false);
      device_ = std::exchange(o.device_, -1);
    }
    return *this;
  }

  static Stream create(bool non_blocking = true, bool drain_on_destroy = false) {
    return Stream(non_blocking, drain_on_destroy);
  }

  void reset() noexcept {
    if (stream_) {
      try {
        DeviceGuard guard(device_);
        if (drain_) drain_teardown(stream_);
        (void)cudaStreamDestroy(stream_);
      } catch (...) {}
      stream_ = nullptr;
    }
    drain_ = false;
    device_ = -1;
  }

  cudaStream_t get() const noexcept { return stream_; }
  int device() const noexcept { return device_; }
  explicit operator bool() const noexcept { return stream_ != nullptr; }
  operator cudaStream_t() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
  bool drain_ = false;
  int device_ = -1;
};

class Event {
 public:
  Event() = default;
  explicit Event(unsigned flags) {
    CUDA_CHECK(cudaGetDevice(&device_));
    CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
  }
  ~Event() noexcept { reset(); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  Event(Event&& o) noexcept : event_(std::exchange(o.event_, nullptr)), device_(std::exchange(o.device_, -1)) {}
  Event& operator=(Event&& o) noexcept {
    if (this != &o) {
      reset();
      event_ = std::exchange(o.event_, nullptr);
      device_ = std::exchange(o.device_, -1);
    }
    return *this;
  }

  static Event create(unsigned flags = cudaEventDisableTiming) { return Event(flags); }

  void reset() noexcept {
    if (event_) {
      try {
        DeviceGuard guard(device_);
        (void)cudaEventDestroy(event_);
      } catch (...) {}
      event_ = nullptr;
      device_ = -1;
    }
  }

  void record(cudaStream_t s) const { CUDA_CHECK(cudaEventRecord(event_, s)); }
  void wait_on(cudaStream_t s) const { CUDA_CHECK(cudaStreamWaitEvent(s, event_)); }
  void sync() const { CUDA_CHECK(cudaEventSynchronize(event_)); }
  void sync_nothrow() const noexcept {
    if (event_) cudaEventSynchronize(event_);
  }

  cudaEvent_t get() const noexcept { return event_; }
  int device() const noexcept { return device_; }
  explicit operator bool() const noexcept { return event_ != nullptr; }
  operator cudaEvent_t() const noexcept { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
  int device_ = -1;
};

class StreamSyncGuard {
 public:
  explicit StreamSyncGuard(cudaStream_t s) noexcept : stream_(s) {}
  ~StreamSyncGuard() noexcept { sync(); }
  StreamSyncGuard(const StreamSyncGuard&) = delete;
  StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;

  void dismiss() noexcept { synced_ = true; }
  void sync() noexcept {
    if (synced_) return;
    synced_ = true;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream_, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone)
      drain_teardown(stream_);
  }

 private:
  cudaStream_t stream_ = nullptr;
  bool synced_ = false;
};

}
