# Патчи для `w9line/so101_ArUco-tools`

## `so101_aruco_stack_fix_9c78e5d.patch`
Исправляет укладку кубик-на-кубик (`stack_cube → verify_stack`) на чистом RGB без чтения ground-truth из MuJoCo:
- делегирует `stack_cube` в `_place_on_cube` (убирает `NameError: transform_point`);
- поправляет высоту отпускания `release_z_m` (`support_top_z + CUBE_SIZE_M / 2 + 6 mm`);
- добавляет 1-шаговое визуальное доведение по `wrist` RGB (`_wrist_pixel_to_base_z`);
- добавляет проекцию верхнего кубика на плоскость второго слоя (`z ≈ 45 mm`) и межкадровую проверку стабильности в `verify_stack_rgb`.

## Воспроизводимая сборка симулятора на другом ноутбуке
```bash
git clone https://github.com/w9line/so101_ArUco-tools.git ../so101_ArUco-tools
cd ../so101_ArUco-tools && git fetch --all
git checkout -B local/combined-aruco-v2 b3d209e7e6f55a31d71bc268ddbeab084d352d29
git merge --no-edit fa269ad480d3a0de86987c6faa4c0744ea87bfd7
git merge --no-edit f9451945317a96e7e273a38879d10ea5ec851722
git merge --no-edit 29a0880cf15a308ebf051603c6c74278a8783c60
git apply ../vlm-orchestration-so101-dev/patches/so101_aruco_stack_fix_9c78e5d.patch
```

## Запуск живого стенда
```bash
python -m demo.server --host 127.0.0.1 --port 8765 --backend aruco
```
