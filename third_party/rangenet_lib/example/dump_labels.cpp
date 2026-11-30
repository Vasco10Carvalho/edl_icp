/* Copyright (c) 2026 Vasco/Codex helper.
 *
 * Uses the existing rangenet_lib inference path to export SemanticKITTI-style
 * .label files that can be evaluated alongside other external models.
 */

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/filesystem.hpp>
namespace fs = boost::filesystem;

#include <boost/program_options.hpp>
namespace po = boost::program_options;

#include <selector.hpp>
namespace cl = rangenet::segmentation;

namespace {

std::vector<float> load_scan(const fs::path& scan_path, uint32_t* num_points_out) {
  std::ifstream in(scan_path.string().c_str(), std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("Could not open scan: " + scan_path.string());
  }

  in.seekg(0, std::ios::end);
  uint32_t num_points = static_cast<uint32_t>(in.tellg() / (4 * sizeof(float)));
  in.seekg(0, std::ios::beg);

  std::vector<float> values(4 * num_points);
  in.read(reinterpret_cast<char*>(&values[0]), 4 * num_points * sizeof(float));
  *num_points_out = num_points;
  return values;
}

std::vector<uint32_t> logits_to_labels(
    const std::vector<std::vector<float>>& semantic_scan,
    const std::vector<int>& label_map,
    uint32_t num_points) {
  std::vector<uint32_t> labels(num_points, 0);
  for (uint32_t i = 0; i < num_points; ++i) {
    int best_class = 0;
    float best_score = semantic_scan[i][0];
    for (int32_t cls = 1; cls < static_cast<int32_t>(semantic_scan[i].size()); ++cls) {
      if (semantic_scan[i][cls] > best_score) {
        best_score = semantic_scan[i][cls];
        best_class = cls;
      }
    }
    labels[i] = static_cast<uint32_t>(label_map[best_class]);
  }
  return labels;
}

void save_labels(const fs::path& output_path, const std::vector<uint32_t>& labels) {
  fs::create_directories(output_path.parent_path());
  std::ofstream out(output_path.string().c_str(), std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("Could not open output file: " + output_path.string());
  }
  out.write(reinterpret_cast<const char*>(labels.data()), labels.size() * sizeof(uint32_t));
}

std::vector<fs::path> collect_scans(const fs::path& scan_dir, std::size_t limit) {
  if (!fs::is_directory(scan_dir)) {
    throw std::runtime_error("Scan directory does not exist: " + scan_dir.string());
  }

  std::vector<fs::path> scans;
  for (fs::directory_iterator it(scan_dir); it != fs::directory_iterator(); ++it) {
    if (fs::is_regular_file(*it) && it->path().extension() == ".bin") {
      scans.push_back(it->path());
    }
  }

  std::sort(scans.begin(), scans.end());
  if (limit > 0 && scans.size() > limit) {
    scans.resize(limit);
  }
  return scans;
}

}  // namespace

int main(int argc, const char* argv[]) {
  std::string scan;
  std::string scan_dir;
  std::string output;
  std::string output_dir;
  std::string path;
  std::string backend = "tensorrt";
  bool verbose = false;
  std::size_t limit = 0;

  try {
    po::options_description desc{"Options"};
    desc.add_options()
        ("help,h", "Help screen")
        ("scan,s", po::value<std::string>(&scan), "Single LiDAR scan to infer")
        ("scan-dir,S", po::value<std::string>(&scan_dir), "Directory with .bin scans")
        ("output,o", po::value<std::string>(&output), "Output .label path for single-scan mode")
        ("output-dir,O", po::value<std::string>(&output_dir), "Output directory for batch mode")
        ("path,p", po::value<std::string>(&path), "Directory containing the RangeNet++ model")
        ("backend,b", po::value<std::string>(&backend)->default_value("tensorrt"), "Inference backend")
        ("limit,n", po::value<std::size_t>(&limit)->default_value(0), "Optional max number of scans in batch mode")
        ("verbose,v", po::bool_switch(&verbose), "Verbose mode");

    po::variables_map vm;
    po::store(parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    if (vm.count("help")) {
      std::cout << desc << std::endl;
      return 0;
    }

    const bool single_mode = !scan.empty();
    const bool batch_mode = !scan_dir.empty();
    if (single_mode == batch_mode) {
      std::cerr << "Specify exactly one of --scan or --scan-dir." << std::endl;
      return 1;
    }
    if (path.empty()) {
      std::cerr << "Missing --path." << std::endl;
      return 1;
    }
    if (single_mode && output.empty()) {
      std::cerr << "Missing --output for single-scan mode." << std::endl;
      return 1;
    }
    if (batch_mode && output_dir.empty()) {
      std::cerr << "Missing --output-dir for batch mode." << std::endl;
      return 1;
    }
  } catch (const po::error& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
  }

  std::cout << std::setfill('=') << std::setw(80) << "" << std::endl;
  std::cout << "path: " << path << std::endl;
  std::cout << "backend: " << backend << std::endl;
  std::cout << "verbose: " << verbose << std::endl;
  std::cout << std::setfill('=') << std::setw(80) << "" << std::endl;

  std::unique_ptr<cl::Net> net = cl::make_net(path + "/", backend);
  net->verbosity(verbose);
  const std::vector<int> label_map = net->getLabelMap();

  try {
    if (!scan.empty()) {
      uint32_t num_points = 0;
      const fs::path scan_path(scan);
      const fs::path output_path(output);
      std::vector<float> values = load_scan(scan_path, &num_points);
      std::vector<std::vector<float>> semantic_scan = net->infer(values, num_points);
      std::vector<uint32_t> labels = logits_to_labels(semantic_scan, label_map, num_points);
      save_labels(output_path, labels);
      std::cout << "Wrote " << output_path.string() << " with " << num_points << " labels." << std::endl;
    } else {
      const fs::path scan_dir_path(scan_dir);
      const fs::path output_dir_path(output_dir);
      std::vector<fs::path> scans = collect_scans(scan_dir_path, limit);
      std::cout << "Found " << scans.size() << " scans in " << scan_dir_path.string() << std::endl;
      for (std::size_t idx = 0; idx < scans.size(); ++idx) {
        uint32_t num_points = 0;
        std::vector<float> values = load_scan(scans[idx], &num_points);
        std::vector<std::vector<float>> semantic_scan = net->infer(values, num_points);
        std::vector<uint32_t> labels = logits_to_labels(semantic_scan, label_map, num_points);
        fs::path out_path = output_dir_path / scans[idx].stem();
        out_path.replace_extension(".label");
        save_labels(out_path, labels);
        if ((idx + 1) % 50 == 0 || idx + 1 == scans.size()) {
          std::cout << "[" << (idx + 1) << "/" << scans.size() << "] "
                    << scans[idx].filename().string() << " -> "
                    << out_path.filename().string() << std::endl;
        }
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << std::endl;
    return 1;
  }

  return 0;
}
