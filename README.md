# RT-DETR Pre-Decoder Feature Enhancement: CCE → CF-only

Official code for the paper: **"Channel Fusion Attention at the Pre-Decoder Junction: A Design Space Exploration for RT-DETR-based Defect Detection"**

Submitted to *The Visual Computer* (Springer), 2026.

## TL;DR

We systematically explore what feature enhancement mechanism is effective at RT-DETR's pre-decoder position. Through 7-variant ablation of a three-branch framework (CCE: Cross/CF/ELA) across three industrial defect datasets, we find that **Channel Fusion attention (CF) alone accounts for all performance gains**, while spatial branches are architecturally redundant.

## Key Files

| File | Description |
|------|-------------|
| `models/cgcf_rtdetr.py` | CCE framework + CF-only + SE-preD + all ablation variants |
| `models/head.py` | Modified RT-DETR decoder with feat_mode dispatch |
| `scripts/train.py` | Training script with full feat-mode support |
| `scripts/eval_test.py` | Unified test-set evaluation script |
| `analysis/per_class_analysis.py` | Per-class AP + confusion matrix |
| `analysis/vis_detection_compare.py` | Qualitative detection comparison |

## Citation

```bibtex
@article{rtdetr-cf-only-2026,
  title={Channel Fusion Attention at the Pre-Decoder Junction: A Design Space Exploration for RT-DETR-based Defect Detection},
  author={},
  journal={The Visual Computer},
  year={2026},
  note={Under review}
}
```

## License

MIT License. See LICENSE file.
