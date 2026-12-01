# Эксперимент Figure 5l,m, плоскость fish001/z002

`light-preset.json` содержит параметры рабочего пресета с центральным профилем четвёртой степени, настройки кропа и seed трёх сцен. `weights_best.h5` и `model_config.json` — веса и конфигурация сегментатора, использованного для сравнения с Cellpose.

Для эксперимента нужен один HDF5 из открытых данных Figure 5l,m, `2026-02-10_10-12-11_fish001_setup0_arena0_HN_preprocessed_data.h5`. Источник данных — Kirchberger, Bahl и Boulanger-Weill, [Zenodo](https://doi.org/10.5281/zenodo.19598932).

## Референс и инференс

Из корня репозитория, в том же окружении Python 3.10 или 3.11:

```bash
python -m pip install -r training/plane20/requirements.txt 'h5py>=3.10'

python reproduction/figure5lm/extract_reference.py \
  /path/to/2026-02-10_10-12-11_fish001_setup0_arena0_HN_preprocessed_data.h5 \
  outputs/figure5lm/reference

python -m training.plane20.center_inference predict \
  --run reproduction/figure5lm --image outputs/figure5lm/reference/reference.tiff \
  --frame 0 --threshold 0.30 --mask-threshold 0.50 \
  --output outputs/figure5lm/prediction
```

Сравнивайте `labels_preview.tiff` и `overlay.png` с `cellpose.tiff` из каталога референса. Полные маски находятся в `instances.npz` и могут перекрываться. Центры двух показанных в статье кропов заданы как `(y, x) = (526, 85)` и `(668, 643)`.

SHA-256 весов: `be2ccc6cc36dbe80f0c61345e4df7f06b58711605aed247079211a9b73e65d20`.

## Пресет Light Lab

```bash
python -m calibration_lab --open --light-preset reproduction/figure5lm/light-preset.json
```

Откройте извлечённый TIFF, внесите свою разметку и запустите генерацию с ростом масок. Пресет задаёт свечение после подгонки остальных параметров. Исходная ручная разметка и геометрия трёх сцен в репозитории отсутствуют, поэтому новый прогон с этим пресетом может давать другие расположения сом и численные метрики.
