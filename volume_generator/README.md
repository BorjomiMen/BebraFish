# Синтетические срезы с общими ID сом

Код эксперимента перенесён из `2c7bc88`. Он читает четыре плоскости Figure 5l,m и соответствующие маски Cellpose из одного HDF5. Используйте файл `2026-02-10_10-12-11_fish001_setup0_arena0_HN_preprocessed_data.h5`. [Данные Zenodo](https://doi.org/10.5281/zenodo.19598932)

Из корня репозитория:

```bash
python -m pip install -r volume_generator/requirements.txt

reference=/path/to/2026-02-10_10-12-11_fish001_setup0_arena0_HN_preprocessed_data.h5
python -m volume_generator.generate_zenodo \
  --reference "$reference" --seed 42 --fill-contacts --smaller-somata \
  --split-largest-fraction 0.62 --output outputs/volume/scene
python -m volume_generator.close_contact_gaps \
  --source outputs/volume/scene --output outputs/volume/closed
python -m volume_generator.render_zenodo_count_fit \
  --source outputs/volume/closed --refine-appearance --output outputs/volume/final
```

В итоговом каталоге сохраняются `image.ome.tif`, `instances.npz`, сравнения с референсом и отчёт. Для срезов на другой сетке используйте ту же сцену и сохранённое соответствие ID:

```bash
python -m volume_generator.reslice --scene outputs/volume/scene/scene.npz \
  --dense-gap-fill outputs/volume/final/dense_gap_fill.npz \
  --soma-id-map outputs/volume/final/soma_id_map.npz \
  --n-planes 7 --z-start-um 5 --z-step-um 5 --pixel-um 0.315 \
  --output outputs/volume/reslice.npz
```

Массивы срезов используют оси ZYX. Соме с ID `cell_id[i]` соответствуют индексы между `instance_offsets[i]` и `instance_offsets[i+1]` в `instance_voxel_index`.
