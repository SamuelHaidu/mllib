#include "ml/callbacks.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "ml/model.hpp"

namespace ml {

namespace fs = std::filesystem;

namespace {
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string fmt_time(double s) {
    char buf[32];
    if (s < 60) {
        std::snprintf(buf, sizeof buf, "%.0fs", s);
    } else if (s < 3600) {
        std::snprintf(
            buf, sizeof buf, "%dm%02ds", static_cast<int>(s) / 60, static_cast<int>(s) % 60
        );
    } else {
        std::snprintf(
            buf, sizeof buf, "%dh%02dm", static_cast<int>(s) / 3600, (static_cast<int>(s) / 60) % 60
        );
    }
    return buf;
}

std::string fmt_value(double v) {
    char         buf[32];
    const double a = std::fabs(v);
    if (a != 0 && (a < 1e-3 || a >= 1e5)) {
        std::snprintf(buf, sizeof buf, "%.3e", v);
    } else {
        std::snprintf(buf, sizeof buf, "%.4f", v);
    }
    return buf;
}
}  // namespace

// ---- Logs ------------------------------------------------------------------------------------

void Logs::set(const std::string& name, double v) {
    for (auto& [n, x] : items_) {
        if (n == name) {
            x = v;
            return;
        }
    }
    items_.emplace_back(name, v);
}

double Logs::get(const std::string& name, double fallback) const {
    for (const auto& [n, x] : items_) {
        if (n == name) {
            return x;
        }
    }
    return fallback;
}

bool Logs::has(const std::string& name) const {
    for (const auto& [n, x] : items_) {
        if (n == name) {
            return true;
        }
    }
    return false;
}

// ---- ProgressBar -----------------------------------------------------------------------------

ProgressBar::ProgressBar(int width, double ema) : width_(width), ema_(ema) {
    ML_CHECK(ema >= 0 && ema < 1, "ProgressBar: ema must be in [0, 1)");
}

void ProgressBar::on_train_begin(Model& /*m*/, const FitInfo& info) {
    info_ = info;
    tty_  = isatty(STDOUT_FILENO) != 0;
}

void ProgressBar::on_epoch_begin(Model& /*m*/, int epoch) {
    if (ema_ > 0) {
        std::printf("Epoch %d/%d (live metrics: EMA %.3g)\n", epoch + 1, info_.epochs, ema_);
    } else {
        std::printf("Epoch %d/%d\n", epoch + 1, info_.epochs);
    }
    std::fflush(stdout);
    t0_        = now();
    last_draw_ = -1;
}

void ProgressBar::draw(std::int64_t done, const Logs& logs, bool final) {
    const double       el     = now() - t0_;
    const std::int64_t total  = info_.steps_per_epoch;
    const double       per    = done > 0 ? el / static_cast<double>(done) : 0;
    const int          digits = static_cast<int>(std::to_string(total).size());
    std::string        line   = std::to_string(done);
    line.insert(0, static_cast<std::size_t>(digits) - line.size(), ' ');
    line += "/" + std::to_string(total) + " [";
    const auto filled = static_cast<int>(
        static_cast<double>(width_) * static_cast<double>(done)
        / static_cast<double>(std::max<std::int64_t>(total, 1))
    );
    for (int i = 0; i < width_; ++i) {
        line += i < filled ? '=' : (i == filled && !final ? '>' : '.');
    }
    line += "] - ";
    line += final ? fmt_time(el) : "ETA " + fmt_time(per * static_cast<double>(total - done));
    char buf[32];
    std::snprintf(buf, sizeof buf, " - %.1fms/step", per * 1e3);
    line += buf;
    for (const auto& [k, v] : logs.items()) {
        line += " - " + k + ": " + fmt_value(v);
    }
    std::printf("%s%s%s", tty_ ? "\r\033[K" : "", line.c_str(), final || !tty_ ? "\n" : "");
    std::fflush(stdout);
}

void ProgressBar::on_batch_end(Model& /*m*/, std::int64_t batch, const Logs& step) {
    Logs logs = step;
    if (ema_ > 0) {  // smooth every metric but the learning rate; continues across epochs
        ++seen_;
        const double correct = 1.0 - std::pow(ema_, static_cast<double>(seen_));
        for (const auto& [k, v] : step.items()) {
            if (k == "lr") {
                continue;
            }
            const double a = ema_ * avg_.get(k) + (1.0 - ema_) * v;
            avg_.set(k, a);
            logs.set(k, a / correct);
        }
    }
    if (!tty_) {
        return;  // files get the epoch line only
    }
    const double t = now();
    if (t - last_draw_ < 0.1 && batch + 1 < info_.steps_per_epoch) {
        return;
    }
    last_draw_ = t;
    draw(batch + 1, logs, false);
}

void ProgressBar::on_epoch_end(Model& /*m*/, int /*epoch*/, const Logs& logs) {
    Logs shown;
    for (const auto& [k, v] : logs.items()) {
        if (k != "time") {
            shown.set(k, v);
        }
    }
    draw(info_.steps_per_epoch, shown, true);
}

// ---- CsvLogger -------------------------------------------------------------------------------

CsvLogger::CsvLogger(std::string path) : path_(std::move(path)) {
}

void CsvLogger::on_epoch_end(Model& /*m*/, int epoch, const Logs& logs) {
    const bool    fresh = !fs::exists(path_);
    std::ofstream out(path_, std::ios::app);
    ML_CHECK(out.good(), "cannot write " + path_);
    if (fresh) {
        out << "epoch";
        for (const auto& [k, v] : logs.items()) {
            out << ',' << k;
        }
        out << '\n';
    }
    out << epoch + 1;
    for (const auto& [k, v] : logs.items()) {
        out << ',' << v;
    }
    out << '\n';
}

// ---- ModelCheckpoint -------------------------------------------------------------------------

ModelCheckpoint::ModelCheckpoint(std::string dir, int every, int keep, std::string subdir)
    : dir_(std::move(dir)),
      subdir_(std::move(subdir)),
      every_(every),
      keep_(keep) {
}

void ModelCheckpoint::on_epoch_end(Model& m, int epoch, const Logs& /*logs*/) {
    const int done = epoch + 1;
    if (every_ <= 0 || done % every_ != 0) {
        return;
    }
    const fs::path sub = fs::path(dir_) / subdir_;
    fs::create_directories(sub);
    const fs::path file = sub / ("epoch_" + std::to_string(done) + ".safetensors");
    m.save(file.string());
    fs::copy_file(file, fs::path(dir_) / "last.safetensors", fs::copy_options::overwrite_existing);
    const int old = done - keep_ * every_;
    if (keep_ > 0 && old > 0) {
        fs::remove(sub / ("epoch_" + std::to_string(old) + ".safetensors"));
    }
}

}  // namespace ml
