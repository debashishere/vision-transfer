# Swagger Test Walkthrough

This walkthrough creates a deterministic collection, ingests three local images, samples uncertain items, trains a collection adapter, and tests text and image retrieval.

## 1. Start the backend

From the repository root:

```bash
./run.sh api
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Use **Try it out** on each endpoint below.

## 2. Create the test collection

Endpoint:

```text
POST /collections
```

Request body:

```json
{
  "collection_id": "swagger_demo_catalog",
  "description": "Deterministic Swagger test catalog",
  "metadata": {
    "purpose": "e2e-validation",
    "owner": "vision-transfer"
  }
}
```

Expected response: HTTP `201`.

## 3. Ingest the image fixtures

Endpoint:

```text
POST /collections/{collection_id}/items
```

Set `collection_id` to `swagger_demo_catalog`.

Use this body. The paths are absolute because the backend process must be able to read them:

```json
{
  "items": [
    {
      "item_id": "blue_fixture_001",
      "image_path": "/Users/debashisroy/Documents/vision-transfer/postman/test-data/blue.ppm",
      "group_id": "blue_product",
      "metadata": {
        "category": "footwear",
        "color": "blue",
        "price": 120,
        "status": "active"
      }
    },
    {
      "item_id": "red_fixture_001",
      "image_path": "/Users/debashisroy/Documents/vision-transfer/postman/test-data/red.ppm",
      "group_id": "red_product",
      "metadata": {
        "category": "footwear",
        "color": "red",
        "price": 95,
        "status": "active"
      }
    },
    {
      "item_id": "green_fixture_001",
      "image_path": "/Users/debashisroy/Documents/vision-transfer/postman/test-data/green.ppm",
      "group_id": "green_product",
      "metadata": {
        "category": "accessories",
        "color": "green",
        "price": 60,
        "status": "active"
      }
    }
  ]
}
```

Expected response:

```json
{
  "status": "success",
  "ingested_count": 3,
  "total_items": 3,
  "failed_items": []
}
```

## 4. Sample uncertain items

Endpoint:

```text
POST /collections/{collection_id}/active-learning/sample
```

Request body:

```json
{
  "sample_size": 2,
  "k_clusters": 2
}
```

Expected response: HTTP `200`, with two entries in `samples`.

## 5. Train the collection adapter

Endpoint:

```text
POST /collections/{collection_id}/active-learning/fine-tune
```

Use this text label for the blue fixture:

```text
A blue footwear product photographed for a visual catalog
```

Request body:

```json
{
  "training_pairs": [
    {
      "item_id": "blue_fixture_001",
      "text": "A blue footwear product photographed for a visual catalog"
    }
  ],
  "epochs": 1,
  "learning_rate": 0.01
}
```

Expected response: HTTP `202` with `status: "accepted"`.

## 6. Test text search

Endpoint:

```text
POST /collections/{collection_id}/search
```

Request body:

```json
{
  "query_text": "blue footwear",
  "top_k": 3,
  "group_by": true,
  "filter": {
    "category": "footwear"
  }
}
```

Expected behavior:

- `query_modality` is `text`.
- Only blue and red footwear items are returned.
- `blue_fixture_001` should rank first for the blue prompt.

Additional text prompts to try:

```text
red footwear product
bright green accessory
minimal blue running shoe
active footwear under 100 dollars
```

For the price filter, use:

```json
{
  "query_text": "footwear",
  "top_k": 5,
  "filter": {
    "category": "footwear",
    "price": {
      "$lte": 100
    }
  }
}
```

## 7. Test image search

Use the same search endpoint with `multipart/form-data` instead of JSON.

Set:

- `file`: `/Users/debashisroy/Documents/vision-transfer/postman/test-data/blue.ppm`
- `top_k`: `3`
- `group_by`: `true`

Expected behavior:

- `query_modality` is `image`.
- `blue_fixture_001` should be returned first.
- Results include similarity scores and metadata.

Repeat with `red.ppm` and `green.ppm` to test the other fixtures.

## 8. Verify persistence

Stop and restart the backend, then call:

```text
GET /collections
```

`swagger_demo_catalog` should still be present with `total_items: 3`.

## 9. Clean up

When finished:

```text
DELETE /collections/swagger_demo_catalog
```

Expected response: HTTP `200`.

## Interpretation

The similarity scores are model-dependent and should not be compared to a fixed threshold for this three-image smoke test. The important checks are successful ingestion, non-empty results, metadata filtering, expected modality, and the matching fixture ranking first for its corresponding prompt or image.
