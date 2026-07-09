from heimdall_vision.models.smoke import PackageInventory, collect_model_stack_inventory, run_model_stack_smoke


def test_model_stack_smoke_reports_packages_without_strict_failure() -> None:
    record = run_model_stack_smoke(run_inference=False)

    assert "system" in record
    assert "checks" in record
    assert {package["import_name"] for package in record["packages"]} >= {
        "ultralytics",
        "fast_alpr",
        "onnxruntime",
        "torch",
    }


def test_package_inventory_serializes() -> None:
    inventory = PackageInventory(
        import_name="example",
        distribution_names=["example"],
        available=False,
        error="missing",
    )

    assert inventory.to_record()["error"] == "missing"


def test_collect_model_stack_inventory_is_metadata_only() -> None:
    inventory = collect_model_stack_inventory()

    assert len(inventory) == 4
