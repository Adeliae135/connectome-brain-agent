from data.empirical.public_datasets.discover_abc_atlas import discover_from_cache


class FakeAbcCache:
    list_manifest_file_names = [
        "releases/20250331/manifest.json",
        "releases/20250531/manifest.json",
    ]
    current_manifest = "releases/20250531/manifest.json"
    list_directories = ["WMB-10X", "WHB-10Xv3"]

    def list_metadata_files(self, directory):
        if directory == "WMB-10X":
            return ["cell_metadata", "gene"]
        raise KeyError(directory)

    def list_data_files(self, directory):
        return []

    def list_expression_matrix_files(self, directory):
        return [f"{directory}/raw", f"{directory}/log2"]

    def list_image_volume_files(self, directory):
        raise KeyError(directory)

    def list_mapmycells_files(self, directory):
        raise KeyError(directory)

    def get_directory_metadata_size(self, directory):
        return "4.65 MB"

    def get_directory_expression_matrix_size(self, directory):
        return "104.16 GB"

    def get_directory_image_volume_size(self, directory):
        raise KeyError(directory)

    def get_directory_mapmycells_size(self, directory):
        raise KeyError(directory)


def test_abc_discovery_reads_manifest_and_inventory_without_payload_download():
    report = discover_from_cache(FakeAbcCache())
    assert report["current_manifest"] == "releases/20250531/manifest.json"
    assert report["directory_count"] == 2
    assert report["directories"][0]["file_inventory"]["metadata"] == [
        "cell_metadata", "gene"
    ]
    assert report["scientific_payloads_downloaded"] is False
    assert "download" in report["operation"]
