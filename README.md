# [NeurIPS 2026] TrackFish3D: Self-Supervised 3D Tracking of Schooling Fish from Multi-view Videos

<p align="center">
	Patt Phurtivilai<sup>1</sup> &nbsp;
	Zhiyang Dou<sup>1,&dagger;</sup> &nbsp;
	Yifan Wu<sup>1</sup> &nbsp;
	Kinfung Chu<sup>4</sup> &nbsp;
	Yuan Liu<sup>2</sup> &nbsp;
	Lei Yang<sup>1</sup> &nbsp;
	Wenping Wang<sup>3</sup> &nbsp;
	Taku Komura<sup>1,&dagger;</sup>
</p>

<p align="center">
	<sup>1</sup> The University of Hong Kong, Hong Kong, China<br />
	<sup>2</sup> Hong Kong University of Science and Technology, Hong Kong, China<br />
	<sup>3</sup> Texas A&amp;M University, College Station, TX, USA<br />
	<sup>4</sup> Centre for Transformative Garment Production
	<br />
	<sup>&dagger;</sup> Corresponding authors
</p>

<p align="center">
	<a href="https://arxiv.org/abs/2609.38347" target="_blank">
		<img src="https://img.shields.io/badge/arXiv-2609.38347-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv" />
	</a>
	<a href="https://pattgene.github.io/trackfish3d-projectpage/" target="_blank">
		<img src="https://img.shields.io/badge/Project_Page-TrackFish3D-0f766e?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page" />
	</a>
	<a href="https://github.com/pattgene/TrackFish3D" target="_blank">
		<img src="https://img.shields.io/badge/GitHub-TrackFish3D-111827?style=flat-square&logo=github&logoColor=white" alt="GitHub" />
	</a>
	<a href="https://huggingface.co/pattgene/trackfish3d" target="_blank">
		<img src="https://img.shields.io/badge/Hugging_Face-Checkpoint-f59e0b?style=flat-square&logo=huggingface&logoColor=white" alt="Hugging Face" />
	</a>
	<a href="https://drive.google.com/file/d/1Miysj51p1Qpt4J4WskqsPdmEUYFANqBD/view" target="_blank">
		<img src="https://img.shields.io/badge/Data-SynFish-2563eb?style=flat-square&logo=googledrive&logoColor=white" alt="Data" />
	</a>
</p>

Official implementation of **TrackFish3D: Self-Supervised 3D Tracking of Schooling Fish from Multi-view Videos**.

TrackFish3D learns cross-view association and temporal identity consistency from calibrated multi-view detections. The released main model is geometry-only: SAM3 or YOLO26+SAM2 supplies per-camera, per-frame detections, while TrackFish3D performs learned association, triangulation, and 3D tracking without identity or 3D trajectory annotations.

## 🚀 Installation

Python 3.8 or newer is required. Install PyTorch for your CUDA version first if the default package is unsuitable, then install this repository:

```bash
conda create -n trackfish3d python=3.10 -y
conda activate trackfish3d
python -m pip install --upgrade pip
python -m pip install -e .
```

The reported main models use `--no_dino`. Optional DINOv3 experiments default to a DINOv3 checkout at `dinov3/` and weights at:

```text
DINOV3Model/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

Override these locations with `--dino_repo_dir` and `--dino_weights`.

## 🐟 Data Layout

The cleaned **SynFish (SAM3 detections)** release should be extracted with this layout. Each split contains scene JSON files and equally named image directories; ground-truth 3D trajectories are in `gt-traj/`:

```text
synfish/
	train/
		train1.json ... train8.json
		train1/ ... train8/
			cam0/frame_0000.jpeg
			cam1/frame_0000.jpeg
			cam2/frame_0000.jpeg
		gt-traj/train1-gt.csv ... train8-gt.csv
	test/
		test1.json ... test6.json
		test1/ ... test6/
			cam0/frame_0000.jpeg
			cam1/frame_0000.jpeg
			cam2/frame_0000.jpeg
		gt-traj/test1-gt.csv ... test6-gt.csv
```

Scene JSON files contain camera intrinsics `K`, extrinsics `R|T`, synchronized frames, bounding boxes, confidence scores, and optional COCO-RLE masks. Mask centroids are used when available; bounding-box centres are the fallback.

The provided GT CSVs may include frames outside a scene JSON's detection/image range (typically a few trailing frames); for the paper's test protocol, `--match_pred_range` limits evaluation to frames covered by predictions. Two training scenes also have a one-frame GT/image endpoint mismatch (`train2` has image frame 363 without GT; `train8` has image frame 361 without GT). GT CSVs are for evaluation, not training. Do not extend tracks or silently invent GT for these frames.

Extract the public SynFish archive so that `synfish/` contains `train/` and `test/` directly, as shown above. This package uses SAM3 detections; the YOLO26+SAM2 checkpoint needs its corresponding YOLO26+SAM2 detections and cannot be reproduced using this SAM3-only package.

## 🏋️ Training

For a new geometry-only SAM3 training run, use the training split only:

```bash
bash scripts/train_geometry_only.sh \
	/path/to/synfish/train \
	checkpoints/model-name
```

## 🎯 Inference

```bash
python infer.py \
	checkpoints/model-name/best_ckpt.pth \
	/path/to/scene.json \
	/path/to/scene-images \
	--no_dino \
	--output outputs/scene.txt
```

## 📊 Evaluation

```bash
python evaluate.py \
	--pred outputs/test1.txt \
	--gt /path/to/synfish/test/gt-traj/test1-gt.csv \
	--match_pred_range
```

Complete held-out runs are available as:

```bash
bash scripts/evaluate_synfish.sh CHECKPOINT /path/to/synfish/test outputs/synfish
bash scripts/evaluate_zef.sh CHECKPOINT ZEF_ROOT OUTPUT_DIR
```

The official 3D-ZeF dataset is available at: https://huggingface.co/datasets/vapaau/3D-ZeF

## 🤗 Checkpoints

Included checkpoint folders:
- `trackfish3d-SAM3`
- `trackfish3d-YOLO26+SAM2`
- `trackfish3d-3D-ZeF`

## 📚 Citation

If you use TrackFish3D in your research, please cite:

```bibtex
@misc{phurtivilai2026trackfish3dselfsupervised3dtracking,
	title={TrackFish3D: Self-Supervised 3D Tracking of Schooling Fish from Multi-view Videos}, 
	author={Patt Phurtivilai and Zhiyang Dou and Yifan Wu and Kinfung Chu and Yuan Liu and Lei Yang and Wenping Wang and Taku Komura},
	year={2026},
	eprint={2609.38347},
	archivePrefix={arXiv},
	primaryClass={cs.CV},
	url={https://arxiv.org/abs/2609.38347}, 
}
```