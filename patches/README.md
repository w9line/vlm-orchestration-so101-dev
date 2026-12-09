# Патчи для `w9line/so101_ArUco-tools`

## `so101_aruco_fixes_7e0bfdb.patch` (актуальный полный патч поверх 5-веточной сборки `dbdc472`)
Включает все исправления физики и RGB-верификации (без чтения ground-truth из MuJoCo):
1. **Перенос без выпадения кубика:** убран баг `preserve_orientation=True` из экспериментальной ветки `29a0880`, который выкручивал кисть эвристикой `(q[0]-start[0])*0.1` и обрезал `wrist_roll` до `[-45°, +45°]`, сбрасывая кубик при повороте плеча.
2. **Выбор свободных граней при захвате у стенок/соседей (`_choose_grasp_roll_angles`):** при близости стенки контейнера или соседнего кубика `pick` выбирает свободный угол `wrist_roll` (`90°` или `0°`), а при `GRASP_FAILED` автоматически пробует перпендикулярные грани.
3. **Укладка стопкой (`stack_cube → verify_stack`):** делегирование `stack_cube` в `_place_on_cube`, правильная высота `release_z_m`, 1-шаговый `wrist` RGB visual servoing, проекция верхнего кубика на плоскость второго слоя (`z ≈ 45 mm`) и межкадровая проверка стабильности.

## Воспроизводимая сборка симулятора на другом ноутбуке
```bash
git clone https://github.com/w9line/so101_ArUco-tools.git ../so101_ArUco-tools
cd ../so101_ArUco-tools && git fetch --all
git checkout -B local/combined-aruco-v2 b3d209e7e6f55a31d71bc268ddbeab084d352d29
git merge --no-edit fa269ad480d3a0de86987c6faa4c0744ea87bfd7
git merge --no-edit f9451945317a96e7e273a38879d10ea5ec851722
git merge --no-edit 29a0880cf15a308ebf051603c6c74278a8783c60
git apply ../vlm-orchestration-so101-dev/patches/so101_aruco_fixes_7e0bfdb.patch
```

## Запуск живого стенда
```bash
python -m demo.server --host 127.0.0.1 --port 8765 --backend aruco
```
