// mp4 output to a path that does not end in .mp4.
//
// A caller can give any output path, for example a temporary file that ends
// in .tmp. VideoWriter (with and without audio) and mux_audio must write an
// mp4 to it. Needs no model, only ffmpeg on PATH; exits 77 (skip) without it.
// The test writes its files to the current directory.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "audio_io.hpp"
#include "pipeline.hpp"

namespace {

int failures = 0;

// An mp4 file starts with a box of type "ftyp".
void check_mp4(const char* path) {
    char head[12] = {0};
    FILE* f = std::fopen(path, "rb");
    const size_t n = f ? std::fread(head, 1, sizeof(head), f) : 0;
    if (f) std::fclose(f);
    if (n != sizeof(head) || std::memcmp(head + 4, "ftyp", 4) != 0) {
        std::fprintf(stderr, "FAIL: %s is not an mp4 file\n", path);
        ++failures;
    }
}

bool check(bool ok, const char* what, const std::string& err) {
    if (ok) {
        std::printf("ok: %s\n", what);
    } else {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, err.c_str());
        ++failures;
    }
    return ok;
}

} // namespace

int main() {
    if (std::system("ffmpeg -version > /dev/null 2>&1") != 0) {
        std::fprintf(stderr, "skip: ffmpeg is not on PATH\n");
        return 77;
    }
    const int size = 64, fps = 25, frames = 25, sr = 16000;
    const std::vector<uint8_t> rgb((size_t)frames * size * size * 3, 128);
    const std::vector<float> pcm(sr, 0.0f);   // 1 s of silence
    const char* wav = "test_video_writer.wav";
    std::string err;
    if (!check(af::write_wav_f32(wav, pcm.data(), pcm.size(), sr, err), "write the input WAV", err)) return 1;

    const char* with_audio = "test_video_writer_audio.tmp";
    const char* silent = "test_video_writer_silent.tmp";
    const char* muxed = "test_video_writer_muxed.tmp";
    const struct { const char* out; const char* audio; const char* what; } cases[] = {
        {with_audio, wav, "frames and audio to a .tmp path"},
        {silent, "", "frames only to a .tmp path"},
    };
    for (const auto& c : cases) {
        std::remove(c.out);
        af::VideoWriter video;
        err.clear();
        bool ok = video.open("ffmpeg", c.out, c.audio, size, size, fps, err);
        ok = ok && video.write(rgb.data(), frames, err);
        ok = ok && video.close(err);
        if (check(ok, c.what, err)) check_mp4(c.out);
    }
    std::remove(muxed);
    err.clear();
    if (check(af::mux_audio("ffmpeg", silent, wav, muxed, err), "mux_audio to a .tmp path", err)) check_mp4(muxed);

    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    return 0;
}
