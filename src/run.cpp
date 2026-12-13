#include "ml/run.hpp"

#include <filesystem>
#include <fstream>

#include "ml/model.hpp"

namespace ml {

namespace fs = std::filesystem;

Run::Run(std::string dir, const Config& cfg) : dir_(std::move(dir)) {
    fs::create_directories(dir_);
    // Keep the first config; later starts (resumes) write config.resumed.toml beside it.
    const fs::path first = path("config.toml");
    std::ofstream  out(fs::exists(first) ? path("config.resumed.toml") : first.string());
    ML_CHECK(out.good(), "cannot write config to " + dir_);
    out << cfg.dump();
}

std::string Run::path(const std::string& file) const {
    return (fs::path(dir_) / file).string();
}

bool Run::resuming() const {
    return fs::exists(path("last.safetensors"));
}

bool Run::resume(Model& m) const {
    if (!resuming()) {
        return false;
    }
    m.load(path("last.safetensors"));
    std::printf(
        "resumed %s at epoch %d (step %lld)\n",
        dir_.c_str(),
        m.epoch(),
        static_cast<long long>(m.step())
    );
    return true;
}

std::vector<std::shared_ptr<Callback>> Run::callbacks(int checkpoint_every, double ema) const {
    return {
        std::make_shared<ProgressBar>(30, ema),
        std::make_shared<CsvLogger>(path("log.csv")),
        std::make_shared<ModelCheckpoint>(dir_, checkpoint_every)
    };
}

}  // namespace ml
