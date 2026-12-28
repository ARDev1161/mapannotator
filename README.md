# Map Annotator

Инструмент для семантической сегментации двумерных карт помещений, построения
графа зон и генерации описаний задач в формате PDDL для экспериментов с
планированием траекторий роботов. Проект можно запускать как из консоли, так и
в виде ROS 2 ноды, потребляющей `nav_msgs/OccupancyGrid`.

## Возможности

- нормализация карты, удаление шума и корректировка занятых/свободных областей;
- сегментация свободного пространства по нормализованному клиренсу;
- построение графа смежности зон с привязкой к мировым координатам и правилами
  семантической классификации (`config/rules.yaml`);
- генерация PDDL-задач и цветовых превью с отображением графа;
- ROS 2 нода, публикующая результат в `/pddl/map` и `/mapannotator/segmentation`.

## Архитектура

![Архитектура пайплайна](docs/architecture.png)

1. Источники карты: из файла `PGM` (+ `map.yaml`) или из ROS 2.
2. Предобработка (`preparing/`, `utils.hpp`): выравнивание стен, денойзинг,
   морфология. Обход серых островков использует горизонтальные интервалы
   вместо очереди всех пикселей.
3. Сегментация: нормализованный клиренс, ядра по карте расстояний,
   рост зон по минимальному клиренсу пути, слияние малых зон и локальное
   повторное разделение больших. Отдельные полностью наблюдаемые
   прямоугольные комнаты восстанавливаются по свободным пикселям.
   Маски зон хранятся без потерь как упорядоченные по строкам RLE-интервалы
   [x0, x1) в общем координатном кадре; площадь, центроид и наложение
   вычисляются напрямую. Растр строится только локально, если он нужен
   OpenCV для контуров или граничных фильтров.
4. Построение графа (`mapgraph/`): расчет смежности, преобразование пикселей в
   мировые координаты, классификация правилом (`ZoneClassifier`).
   Смежность вычисляется напрямую по RLE-интервалам двух соседних строк;
   центроиды хранятся как координаты, без полноразмерных матриц.
5. Выходы (`pddl/`, `visualization.hpp`, `ros2_node.cpp`): PDDL, визуализация и
   публикация в ROS 2.

## Последовательность семантических действий

![Семантические шаги](docs/semantic_actions.png)

1. Чтение карты и метаданных (`map.yaml` → `MapInfo`).
2. Выравнивание и детектирование доминирующих стен (`MapPreprocessing::mapAlign`).
3. Удаление шума + кадрирование (`generateDenoisedAlone`).
4. Карта евклидовых расстояний до препятствий.
5. Ядра и первоначальный рост по клиренсу пути.
6. Слияние малых зон, локальное разделение больших, центроиды.
7. Построение графа смежности и перевод координат в метрическое пространство.
8. Семантическая классификация правилом (`ZoneClassifier`, `config/rules.yaml`).
9. Генерация PDDL и визуализаций (`PDDLGenerator`, `colorizeSegmentation`).

## Режим сегментации

Единственный рабочий алгоритм — clearance.
Legacy Gaussian сохранён в [архивной ветке archive/gaussian-legacy](https://github.com/ARDev1161/mapannotator/tree/archive/gaussian-legacy)
на коммите [4474c71](https://github.com/ARDev1161/mapannotator/commit/4474c71af5b5a96f41c305f9cf715249c2866d3c)
для воспроизводимости исследований. Он не является точной реализацией статьи Sharif et al.

Удалите MAPANNOTATOR_METHOD=gaussian или замените на clearance;
для ROS 2 используйте segmentation.method: clearance. Старые названия
алгоритмов теперь отклоняются с диагностикой, а не молча переключаются.
Параметры segmentation.max_iter, segmentation.sigma_step и
segmentation.threshold больше не применяются. Параметры восстановления
контуров, seed_clearance_m/seed_clearance_px, сохранены.

Историческое [сравнение со статьёй](docs/comparison_2303_vs_mapannotator.md)
относится к прежней реализации и не описывает рабочий алгоритм.

## Dependencies

The application depends on [OpenCV](https://opencv.org/) and
[yaml-cpp](https://github.com/jbeder/yaml-cpp). On Debian/Ubuntu systems they can
be installed with:

```bash
sudo apt-get install libopencv-dev libyaml-cpp-dev
```

## Building

```bash
mkdir build
cd build
cmake ..
make
```

If CMake cannot find OpenCV or yaml-cpp make sure the development packages are
installed and that the libraries are discoverable via `CMAKE_PREFIX_PATH` or the
`OpenCV_DIR`/`YAML_CPP_DIR` variables.

## Usage

```
./mapannotator <map.pgm> [config.yaml]
```

The program expects a grayscale map image in `.pgm` format and an optional YAML
configuration. It outputs diagnostic information, generates a PDDL problem file
and creates visual previews of the computed zones.

## Configuration

- `map.yaml` — стандартный файл от SLAM/`map_server`, откуда читаются origin,
  `resolution` и угол поворота. Эти данные сохраняются в `MapInfo` и
  используются при переводе пикселей в мировые координаты.
- `config/rules.yaml` — иерархия типов зон и набор приоритетных правил
  классификатора. Доступные признаки: площадь `A`, аспект `AR`, окружность `C`,
  количество соседей `N`, статистики ширины проходов `w_min`, `w_avg` и др.
  Именно этот файл определяет семантику, попадающую в PDDL и визуализацию.
- `ros2_node.cpp` экспортирует параметры, которые можно передавать через
  `ros2 run ... --ros-args -p <name>:=<value>`:
  - `map_topic`, `pddl_topic`, `segmentation_topic`;
  - `denoise.rank_binary_threshold`, `denoise.comp_out_min_area_m2`,
    `denoise.comp_in_min_area_m2`;
  - `dilate.kernel_size`, `dilate.iterations`;
  - `alignment.enable`;
  - segmentation.method — только clearance;
  - segmentation.clearance_cut_ratio, segmentation.clearance_window_m,
    segmentation.min_core_area_m2, segmentation.min_zone_area_m2,
    segmentation.split_min_area_m2, segmentation.split_window_m,
    segmentation.split_min_part_m2;
  - segmentation.seed_clearance_m (или seed_clearance_px) — минимальный
    зазор для восстановления наблюдаемых замкнутых областей; при CLI также
    можно задать robot.radius/robot.diameter. Это не универсальная
    проверка проходимости всех зон.
  - `start_zone`, `goal_zone` (имена в генерируемой PDDL).

## Структура каталогов

```text
.
├── CMakeLists.txt          # сборка CLI и ROS-обвязки
├── config/                 # правила классификации зон (rules.yaml)
├── docs/                   # диаграммы пайплайна и сравнения архитектур
├── mapgraph/               # структура графа зон и экспортеры dot/png
├── pddl/                   # генерация PDDL (PDDLGenerator)
├── preparing/              # стадия предобработки карты
├── scripts/                # вспомогательные утилиты (batch_segment.py)
├── segmentation/           # сегментация свободного пространства
├── test_maps/              # тестовые карты для отладки и бенчмарков
├── thirdparty/             # внешние зависимости (exprtk.hpp)
├── utils.hpp               # общие helpers, используемые по всему проекту
├── visualization.hpp       # формирование цветовых наложений
├── ros2_node.cpp           # входная точка ROS 2 ноды
├── main.cpp                # CLI-интерфейс
├── default.yml             # минимальный конфиг по умолчанию
├── batch_results*/         # артефакты пакетного запуска (gitignored)
└── build/                  # артефакты сборки (gitignored)
```

Ключевые каталоги:

- `segmentation/` — алгоритмы поиска семян, роста регионов и классификации.
- `mapgraph/` — графовая модель зон, преобразование координат и экспорт в DOT.
- `pddl/` — текстовые генераторы задач на основании полученного графа.
- `config/` — пример конфигурации правил (`rules.yaml`), который можно менять под свои классы зон.
- `docs/` — визуальные материалы и диаграммы, на которые ссылаются разделы выше.
- `scripts/` — офлайн-инструменты, например `batch_segment.py` для прогонов по `test_maps`.
- `test_maps/` — эталонные карты; структура подпапок сохраняется в `batch_results`.

### Пакетный запуск без ROS 2

Сборка ROS 2 не обязательна для тестов. После компиляции CLI (`build/mapannotator`)
можно прогнать все `.pgm` (включая вложенные подпапки) из каталога `test_maps`:

```bash
python scripts/batch_segment.py \
    --binary build/mapannotator \
    --maps-dir test_maps \
    --output-dir batch_results \
    --clean-artifacts
```

Для каждой карты скрипт сохраняет stdout/stderr, извлечённый PDDL, копии
`graph.dot`, `graph_preview.png`, `segmentation_overlay.png`, а также summary YAML. Структура подпапок
в `test_maps` сохраняется в `batch_results`. Если рядом с `.pgm` лежит
`map.yaml`/`map.yml` или файл с тем же именем и расширением `.yaml`/`.yml`,
он будет подставлен автоматически; при отсутствии такого файла скрипт подставит
`default.yml`. Для кастомного конфигурационного файла можно
передать `--config path/to/custom.yml`.

## License

This project is distributed under the terms of the MIT license. See
[LICENSE](LICENSE) for details.

## ROS 2 Integration

When ROS 2 and the required message packages are available the project can be
built with an additional node that consumes a `nav_msgs/OccupancyGrid` and
publishes the generated PDDL.

The node subscribes to `/map` by default and publishes to `/pddl/map`. Example
build and run steps:

```bash
mkdir build && cd build
cmake ..
make mapannotator_ros2
ros2 run mapannotator mapannotator_ros2
```

### Неизвестные области на изображении

`segmentation_overlay.png` и изображение ROS `/mapannotator/segmentation`
оставляют неизвестные клетки нейтрально-серыми (205), даже когда поверх них
располагались заливка зоны или линии графа. Для PGM используется точное
значение 205, для `OccupancyGrid` — исходное значение `-1`.
После поворота маска переносится без интерполяции и смещается вместе с
кадрированием. Повторная публикация расширившейся карты использует её новые
наблюдения, а не накопленную маску. Это изменение только изображения:
метки комнат, препятствия, PDDL и прежние контуры для rc_agent не меняются.


Координаты контуров и центров после коррекции ориентации и кадрирования
проецируются в исходную метрическую систему карты; поворот изображения
учитывается вокруг его центра, а смещение ROI — в координатах исходной карты.


Если после обычного поиска нет ни одного семени, допускается одно запасное
семя для полностью измеренной прямоугольной комнаты с наблюдаемыми стенами.
Это исключение не действует на повернутых кадрах, у неизвестной границы или
при наличии другой измеренной свободной области за пределами кадрирования.


### Completely observed disconnected rooms

When the normal pipeline finds no room seeds, an unrotated map made
entirely of separate rectangular rooms can recover regions outside the
largest-contour crop. This fallback requires a measured occupied rim around
each room and retains the existing area and clearance limits. Unknown cells
cannot serve as supporting wall evidence. The original filter and wall
extension rules are unchanged, and existing seeded maps take the usual path.

## Стабильные зоны (экспериментальный режим)

По умолчанию сохранён прежний режим. Чтобы включить трекинг, добавьте в
конфигурацию CLI (второй аргумент после PGM) следующий блок.

```yaml
tracking:
  enabled: true
  map_id: beerbot-lab-floor1
  path: /tmp/beerbot-lab.zones.json
```

Для ROS 2 те же параметры передаются при запуске.

```bash
MAPANNOTATOR_HEADLESS=1 ros2 run mapannotator mapannotator_ros2 --ros-args \
  -p tracking.enabled:=true \
  -p tracking.map_id:=beerbot-lab-floor1 \
  -p tracking.path:=/tmp/beerbot-lab.zones.json
```

Для постоянного хранения выберите доступный для записи каталог рядом с картой.
У каждой карты должны быть свой файл и свой постоянный идентификатор.
Один файл обслуживает один процесс. При смене помещения или системы координат
перезапустите ноду с другой парой параметров. При несовпадении map_id или
ошибке чтения обработка останавливается до перезаписи файла.

### Что меняется

- До построения графа локальные метки заменяются постоянными ID. В PDDL
  используется `zone_12`, класс задаётся отдельным предикатом, связи
  публикуются в обе стороны. Если заданы `start_zone` и `goal_zone`,
  используйте новые имена. Значения-заглушки по умолчанию не меняются.
- В `/mapannotator/rc_agent_zones` поле `id` соответствует номеру PDDL.
  Для ручной разметки остановите ноду, отредактируйте `name` и/или
  `manual_type` в нужной записи JSON и вновь запустите ноду. Например,
  `"name":"Кухня","manual_type":"Room.Kitchenette"`. Допустимы пути
  из config/rules.yaml. Пустая строка снимает ручное назначение.
  Имя для отображения не меняет символ в PDDL.
- Повторная публикация той же сетки с новой меткой времени использует кэш
  ROS 2 в памяти. После перезапуска сегментация строится заново и получает
  ID из снимка. Изменение любого значения сетки запускает новый расчёт.
- Смена известного автоматического типа требует трёх подтверждений.
  В режиме CLI каждый запуск считается отдельным наблюдением.

### Как устроено сопоставление

Отпечаток включает ячейки мировой сетки с шагом 15 см и до 24 разнесённых
локальных максимумов карты расстояний с просветом от 20 см. Радиусы измеряются
в метрах до разбиения свободного пространства искусственными границами.
Венгерский алгоритм сопоставляет пики по расстоянию и отношению радиусов,
затем зоны по сумме сходства пиков (35%) и коэффициента Дайса (65%).
При отсутствии пиков используется только перекрытие. Для зон от четырёх
ячеек совпадения с IoU выше 0,5 имеют приоритет при назначении ID, особенно
при полном совпадении. Сохраняются первый и ещё два различных предыдущих
отпечатка в виде отрезков сетки (поле history). Снимки без этого поля
по-прежнему читаются. История ограничена для каждого ID. Веса предварительные.

При пустой сегментации или потере изолированной комнаты проверяются границы
на исходной карте без поворота. Восстанавливаются до 16 прямоугольных
комнат с полностью наблюдаемыми стенами и свободной внутренней кромкой,
если препятствия занимают не более 10% площади. Маски исключают препятствия.
Для остальных конфигураций используется обычная сегментация.

Состояния в JSON — active, merged и missing. При обнаруженном слиянии
сохраняются прежние отпечатки обеих зон. Номера пропавших зон не выдаются
повторно новым зонам. История пока не очищается автоматически. В снимке
хранятся отпечатки для сопоставления, а точные текущие контуры доступны
в сообщении ROS 2. Полностью непересекающиеся зоны не сопоставляются.
Значительные деформации после loop closure и разделение открытых залов
требуют проверки на записях SLAM.

### Проверка

```bash
cmake -S . -B build -DMAPANNOTATOR_BUILD_ROS2=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

Отдельная проверка трекера на 120 синтетических зонах со случайными пропусками,
сдвигом границ, потерей пиков и перестановкой меток запускается без OpenCV.

```bash
g++ -std=c++17 -O2 tracking/tracker.cpp tests/tracking_stress.cpp -o /tmp/tracking_stress
/tmp/tracking_stress
```

## Фильтры зон (необязательные)

Фильтры применяются после сегментации и не зависят от её метода: каждый получает
маску зоны и маски входной карты (наблюдаемое свободное пространство и неизвестные
клетки) в кадре зон и решает, оставить ли зону. Отклонённые зоны не попадают в граф,
трекинг, PDDL и сообщение для rc_agent. По умолчанию фильтры выключены.

| Фильтр | Убирает | Параметры (по умолчанию) |
|---|---|---|
| `unknown_fringe` | узкие полосы, у которых граница в основном неизвестность: лучи лидара через двери и окна в неисследованное пространство | `max_unknown_border` 0.4, `min_p90_clearance_m` 0.75 |
| `min_clearance` | зоны, где нет клетки с таким просветом (робот не помещается) | `min_clearance_m` 0.25 |

CLI: блок `zone_filters` в YAML-конфиге (пример в `default.yml`).
ROS 2: `-p "zone_filters.enabled:=[unknown_fringe,min_clearance]"` и
`-p zone_filters.unknown_fringe.max_unknown_border:=0.4` и т. п.
Причина каждого удаления пишется в лог.

Новый фильтр: класс-наследник `zone_filters::ZoneFilter` и запись в `registry()`
в `zone_filters/zone_filters.cpp`; сегментацию менять не нужно.

### Малоресурсная headless-сборка

Для бортового компьютера можно собрать OpenCV без Qt/GTK, GDAL, DICOM и
неиспользуемых кодеков. Штатная desktop-сборка не меняется. Пример для
OpenCV 4.10.0 (исходники официального тега должны быть доступны локально):

    sh scripts/build_minimal_opencv.sh /path/to/opencv /path/to/opencv-build /path/to/opencv-install
    cmake -S . -B build-embedded -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DMAPANNOTATOR_BUILD_ROS2=OFF -DOpenCV_DIR=/path/to/opencv-install/lib/cmake/opencv4
    cmake --build build-embedded --parallel
    MAPANNOTATOR_HEADLESS=1 ./build-embedded/mapannotator map.pgm default.yml

Для ROS 2 включите MAPANNOTATOR_BUILD_ROS2 (или используйте соответствующую
сборку OpenCV в Yocto/colcon). Тесты сравнения скелетизации требуют
дополнительный модуль ximgproc; он не нужен рабочим бинарникам.

Отдельные файлы graph.dot и graph_preview.png можно отключить параметром
diagnostics.graph_files: false в конфигурации CLI или одноимённым ROS 2
параметром. По умолчанию они генерируются как раньше; сегментация, PDDL,
семантический граф и публикуемое изображение при отключении остаются.
