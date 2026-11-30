import json

from samples import build_golden_qa, build_products, ensure_sample_files


def test_catalog_has_1000_unique_products_with_hyphenated_codes():
    products = build_products()
    assert len(products) == 1000
    assert len({p["product_id"] for p in products}) == 1000
    assert len({p["model_code"] for p in products}) == 1000
    assert all(p["model_code"].startswith(p["base_model"] + "-") for p in products)


def test_golden_qa_covers_three_types_and_points_at_real_products():
    products = build_products()
    golden = build_golden_qa(products)
    ids = {p["product_id"] for p in products}
    assert sorted({g["query_type"] for g in golden}) == ["exact_keyword", "multi_hop", "single_hop"]
    assert all(set(g["reference_product_ids"]) <= ids for g in golden)
    assert all(len(g["reference_product_ids"]) == 2 for g in golden if g["query_type"] == "multi_hop")


def test_sample_files_are_created_once(tmp_path):
    assert set(ensure_sample_files(tmp_path).values()) == {"created"}
    assert set(ensure_sample_files(tmp_path).values()) == {"exists"}
    assert len(json.loads((tmp_path / "korean_products.json").read_text(encoding="utf-8"))) == 1000
