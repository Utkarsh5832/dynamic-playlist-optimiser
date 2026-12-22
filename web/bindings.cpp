// Python bindings for the dpo core, used by the web demo (web/app.py).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "dpo/catalog.hpp"
#include "dpo/ordering.hpp"
#include "dpo/recommender.hpp"

namespace py = pybind11;

namespace {

// Owns the catalog and the recommender built on it. The recommender keeps a
// reference to the catalog, so both live in one object with a stable address.
class Engine {
public:
    explicit Engine(const std::string& csv_path)
        : catalog_(dpo::Catalog::load_csv(csv_path)), recommender_(catalog_) {}

    std::size_t size() const { return catalog_.size(); }

    std::optional<std::size_t> find(const std::string& track_id) const { return catalog_.find(track_id); }

    py::dict song(std::size_t index) const {
        const dpo::Song& s = catalog_.at(index);
        py::dict features;
        for (std::size_t f = 0; f < dpo::kNumFeatures; ++f) features[dpo::kFeatureNames[f]] = s.raw[f];
        py::dict out;
        out["index"] = index;
        out["id"] = s.id;
        out["name"] = s.name;
        out["artist"] = s.artist;
        out["popularity"] = s.popularity;
        out["features"] = features;
        return out;
    }

    // (id, name, artist) for every song, in catalog order; used to build a title lookup.
    std::vector<std::tuple<std::string, std::string, std::string>> titles() const {
        std::vector<std::tuple<std::string, std::string, std::string>> out;
        out.reserve(catalog_.size());
        for (const dpo::Song& s : catalog_.songs()) out.emplace_back(s.id, s.name, s.artist);
        return out;
    }

    std::vector<std::pair<std::size_t, double>> recommend(const std::vector<std::size_t>& seeds, std::size_t k) const {
        check(seeds);
        std::vector<std::pair<std::size_t, double>> out;
        for (const auto& r : recommender_.recommend(seeds, k)) out.emplace_back(r.index, r.score);
        return out;
    }

    // Orders `songs` (catalog indices) with greedy + 2-opt. Returns the new
    // order as catalog indices, the per-step costs of the given and the new
    // order, and summary costs.
    py::dict order(const std::vector<std::size_t>& songs) const {
        check(songs);
        const dpo::TransitionMatrix cost(catalog_, songs);
        std::vector<std::size_t> identity(songs.size());
        for (std::size_t i = 0; i < identity.size(); ++i) identity[i] = i;

        std::vector<std::size_t> best = dpo::best_nearest_neighbour_order(cost);
        const double greedy = dpo::path_cost(cost, best);
        dpo::two_opt(cost, best);

        auto steps = [&](const std::vector<std::size_t>& o) {
            std::vector<double> out;
            for (std::size_t p = 0; p + 1 < o.size(); ++p) out.push_back(cost(o[p], o[p + 1]));
            return out;
        };
        std::vector<std::size_t> ordered;
        for (std::size_t p : best) ordered.push_back(songs[p]);

        py::dict out;
        out["order"] = ordered;
        out["original_steps"] = steps(identity);
        out["optimised_steps"] = steps(best);
        out["original_cost"] = dpo::path_cost(cost, identity);
        out["random_cost"] = dpo::random_order_cost(cost);
        out["greedy_cost"] = greedy;
        out["optimised_cost"] = dpo::path_cost(cost, best);
        return out;
    }

private:
    void check(const std::vector<std::size_t>& songs) const {
        for (std::size_t s : songs)
            if (s >= catalog_.size()) throw py::index_error("song index out of range");
    }

    dpo::Catalog catalog_;
    dpo::Recommender recommender_;
};

}  // namespace

PYBIND11_MODULE(dpo_native, m) {
    m.doc() = "Dynamic Playlist Optimiser core (C++17)";
    py::class_<Engine>(m, "Engine")
        .def(py::init<const std::string&>(), py::arg("csv_path"))
        .def("size", &Engine::size)
        .def("find", &Engine::find, py::arg("track_id"))
        .def("song", &Engine::song, py::arg("index"))
        .def("titles", &Engine::titles)
        .def("recommend", &Engine::recommend, py::arg("seeds"), py::arg("k") = 10,
             py::call_guard<py::gil_scoped_release>())
        .def("order", &Engine::order, py::arg("songs"));
}
