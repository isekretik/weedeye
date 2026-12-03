# Данные

## CWFID (реальные фото с разметкой)

Crop/Weed Field Image Dataset: 60 фото моркови с сорняками (1296×966, RGB),
маски растительности и разметка «культура / сорняк».

1. Скачайте: https://github.com/cwfid/dataset (Code → Download ZIP)
   или `git clone --depth 1 https://github.com/cwfid/dataset.git`
2. Положите содержимое в `data/raw/cwfid/`, должно получиться:

```
data/raw/cwfid/
├── images/        001_image.png ... 060_image.png
├── masks/         001_mask.png ...
├── annotations/   001_annotation.png, 001_annotation.yaml ...
└── train_test_split.yaml
```

В репозитории автора набор уже лежит в `data/raw/cwfid/` (около 90 МБ), поэтому эксперименты запускаются сразу после клонирования. Если в вашей копии данных нет, скачайте их по инструкции выше.

Примечание: в `train_test_split.yaml` номер 28 указан и в train, и в test.
Порог площади подбирается по обучающей части, качество сообщается на тестовой; номер 28 оставлен только в обучающей (`io_utils.load_cwfid_split`).

Лицензия: данные только для некоммерческих исследований, нужно цитировать статью Haug S., Ostermann J., CVPPP 2014 (ECCV 2014 Workshop).

## Разметка

- `annotations/*_annotation.yaml`: растение за растением, тип `weed` или `crop`, полигон или одна точка.
- `annotations/*_annotation.png`: попиксельная разметка, красный = сорняк, зелёный = культура. Полигоны из yaml грубые (покрывают около половины реальных пикселей растения), поэтому для пиксельных метрик используется PNG.

## Синтетика

Генерируется кодом (`src/weeddet/synthetic.py`) по seed, в git не хранится.
