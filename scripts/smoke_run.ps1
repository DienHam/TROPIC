python -m tropic.train `
    --num_examples 8 `
    --outer_iters 3 `
    --inner_epochs 2 `
    --epsilon 0.1 `
    --beta 0.1 `
    --top_k 64 `
    --delta 1e-5 `
    --max_new_tokens 48 `
    --log_file tropic_smoke_run.jsonl
