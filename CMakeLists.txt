cmake_minimum_required(VERSION 3.5)

project(mapannotator LANGUAGES C CXX)

option(MAPANNOTATOR_BUILD_ROS2 "Build ROS 2 node ${PROJECT_NAME}_ros2" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Only the modules the code calls: ${OpenCV_LIBS} without components links every
# installed module (dnn, gapi, calib3d, wechat_qrcode, ...), which the robot then
# has to map and relocate at start for nothing.
include(CTest)
set(MAPANNOTATOR_OPENCV_COMPONENTS core imgproc imgcodecs highgui)
if(BUILD_TESTING)
    list(APPEND MAPANNOTATOR_OPENCV_COMPONENTS ximgproc)
endif()
find_package(OpenCV REQUIRED COMPONENTS ${MAPANNOTATOR_OPENCV_COMPONENTS})
find_package(YAML-CPP REQUIRED)

if(MAPANNOTATOR_BUILD_ROS2)
    find_package(ament_cmake REQUIRED)
    find_package(rclcpp REQUIRED)
    find_package(nav_msgs REQUIRED)
    find_package(std_msgs REQUIRED)
    find_package(sensor_msgs REQUIRED)
endif()

set(ZONEGRAPH_SRC
    tracking/tracker.cpp tracking/geometry.cpp tracking/snapshot.cpp
    mapgraph/zonegraph.hpp mapgraph/zonegraph.cpp mapgraph/build_graph.cpp
    mapgraph/rle_zone_geometry.cpp mapgraph/rle_portals.cpp mapgraph/agent_zone_info.cpp
    mapgraph/zoneconfig.hpp
    mapgraph/zone_graph_dot.hpp mapgraph/zone_graph_draw.hpp
    mapgraph/typeregistry.h mapgraph/typeregistry.cpp
)

set(PREPARING_SRC
    preparing/mappreprocessing.hpp preparing/mappreprocessing.cpp
)

set(SEGMENTATION_SRC
    segmentation/grouped_frontier.cpp segmentation/grouped_frontier_api.hpp
    segmentation/endpoints.h segmentation/legacy_wall_extension.cpp
    segmentation/segmentation.hpp segmentation/segmentation.cpp segmentation/zone_overlay.cpp
    segmentation/labelmapping.hpp
    segmentation/zoneclassifier.h segmentation/zoneclassifier.cpp
)

set(PDDL_SRC
    pddl/pddlgenerator.h pddl/pddlgenerator.cpp
)

# Optional post-segmentation zone filters (off unless configured).
set(ZONE_FILTERS_SRC
    zone_filters/zone_filters.hpp zone_filters/zone_filters.cpp
)

# Compile the native implementation once per build configuration. The CLI,
# ROS node and tests use the same implementation, without ROS dependencies in
# the core.
add_library(mapannotator_core STATIC
    ${ZONEGRAPH_SRC}
    ${PREPARING_SRC}
    ${SEGMENTATION_SRC}
    ${PDDL_SRC}
    ${ZONE_FILTERS_SRC}
    map_processing.cpp map_pipeline.cpp
    utils.hpp config.hpp)
target_link_libraries(mapannotator_core PUBLIC ${OpenCV_LIBS} yaml-cpp)

add_executable(${PROJECT_NAME}_cli main.cpp)
set_target_properties(${PROJECT_NAME}_cli PROPERTIES OUTPUT_NAME ${PROJECT_NAME})
target_link_libraries(${PROJECT_NAME}_cli PRIVATE mapannotator_core)

if(MAPANNOTATOR_BUILD_ROS2)
    add_executable(${PROJECT_NAME}_ros2 ros2_node.cpp)
    target_link_libraries(${PROJECT_NAME}_ros2 mapannotator_core)

    ament_target_dependencies(${PROJECT_NAME}_ros2
                              rclcpp
                              nav_msgs
                              std_msgs
                              sensor_msgs)

    install(TARGETS ${PROJECT_NAME}_ros2
            RUNTIME DESTINATION lib/${PROJECT_NAME})

endif()

install(TARGETS ${PROJECT_NAME}_cli
        RUNTIME DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config
        DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
    add_executable(tracker_test tests/tracker_test.cpp)
    target_link_libraries(tracker_test PRIVATE mapannotator_core)
    add_test(NAME tracker COMMAND tracker_test)
    add_executable(tracking_integration tests/tracking_integration.cpp)
    target_link_libraries(tracking_integration PRIVATE mapannotator_core)
    add_test(NAME tracking_integration COMMAND tracking_integration)

    add_executable(test_component_roi quality/test_component_roi.cpp)
    target_link_libraries(test_component_roi PRIVATE ${OpenCV_LIBS})
    add_test(NAME component_roi COMMAND test_component_roi)
    add_executable(test_sparse_adjacency quality/test_sparse_adjacency.cpp)
    target_link_libraries(test_sparse_adjacency PRIVATE ${OpenCV_LIBS})
    add_test(NAME sparse_adjacency COMMAND test_sparse_adjacency)
    add_executable(test_run_components quality/test_run_components.cpp)
    target_link_libraries(test_run_components PRIVATE ${OpenCV_LIBS})
    add_test(NAME run_components COMMAND test_run_components)
    add_executable(test_crop_components quality/test_crop_components.cpp)
    target_link_libraries(test_crop_components PRIVATE ${OpenCV_LIBS})
    add_test(NAME crop_components COMMAND test_crop_components)
    add_executable(test_tiled_canny quality/test_tiled_canny.cpp)
    target_link_libraries(test_tiled_canny PRIVATE ${OpenCV_LIBS})
    add_test(NAME tiled_canny COMMAND test_tiled_canny)
    add_executable(test_distance_field quality/test_distance_field.cpp)
    target_link_libraries(test_distance_field PRIVATE ${OpenCV_LIBS})
    add_test(NAME distance_field COMMAND test_distance_field)
    add_executable(test_integer_edt quality/test_integer_edt.cpp)
    target_link_libraries(test_integer_edt PRIVATE ${OpenCV_LIBS})
    add_test(NAME integer_edt COMMAND test_integer_edt)
    find_program(MAPANNOTATOR_PYTHON3_EXECUTABLE python3)
    if(MAPANNOTATOR_PYTHON3_EXECUTABLE)
        add_test(NAME overlay_option COMMAND ${MAPANNOTATOR_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/quality/check_overlay_option.py $<TARGET_FILE:${PROJECT_NAME}_cli>)
    endif()
    add_executable(test_zone_overlay quality/test_zone_overlay.cpp)
    target_link_libraries(test_zone_overlay PRIVATE ${OpenCV_LIBS})
    add_test(NAME zone_overlay COMMAND test_zone_overlay)
    add_executable(test_zone_runs quality/test_zone_runs.cpp)
    target_link_libraries(test_zone_runs PRIVATE ${OpenCV_LIBS})
    add_test(NAME zone_runs COMMAND test_zone_runs)
    add_executable(test_indexed_frontier quality/test_indexed_frontier.cpp)
    target_link_libraries(test_indexed_frontier PRIVATE ${OpenCV_LIBS})
    add_test(NAME indexed_frontier COMMAND test_indexed_frontier)
    add_executable(test_hybrid_labels quality/test_hybrid_labels.cpp)
    target_link_libraries(test_hybrid_labels PRIVATE ${OpenCV_LIBS})
    add_test(NAME hybrid_labels COMMAND test_hybrid_labels)
    add_executable(test_packed_area quality/test_packed_area.cpp)
    target_link_libraries(test_packed_area PRIVATE ${OpenCV_LIBS})
    add_test(NAME packed_area COMMAND test_packed_area)
    add_executable(test_label_capacity quality/test_label_capacity.cpp)
    target_link_libraries(test_label_capacity PRIVATE mapannotator_core)
    add_test(NAME label_capacity COMMAND test_label_capacity)
    add_executable(test_clearance_growth quality/test_clearance_growth.cpp)
    target_link_libraries(test_clearance_growth PRIVATE ${OpenCV_LIBS})
    add_test(NAME clearance_growth COMMAND test_clearance_growth)
    add_executable(test_wall_thinning quality/test_wall_thinning.cpp)
    target_link_libraries(test_wall_thinning PRIVATE ${OpenCV_LIBS})
    add_test(NAME wall_thinning COMMAND test_wall_thinning)
    add_executable(test_unknown_dissolution quality/test_unknown_dissolution.cpp)
    target_link_libraries(test_unknown_dissolution PRIVATE mapannotator_core)
    add_test(NAME unknown_dissolution COMMAND test_unknown_dissolution)
    add_executable(test_gray_islands quality/test_gray_islands.cpp)
    target_link_libraries(test_gray_islands PRIVATE mapannotator_core)
    add_test(NAME gray_islands COMMAND test_gray_islands)
    add_executable(test_compressed_gray quality/test_compressed_gray.cpp)
    target_link_libraries(test_compressed_gray PRIVATE mapannotator_core)
    add_test(NAME compressed_gray COMMAND test_compressed_gray)
    add_executable(test_obstacle_filter quality/test_obstacle_filter.cpp)
    target_link_libraries(test_obstacle_filter PRIVATE mapannotator_core)
    add_test(NAME obstacle_filter COMMAND test_obstacle_filter)
    set_tests_properties(obstacle_filter PROPERTIES ENVIRONMENT "MAPANNOTATOR_HEADLESS=1")

    add_executable(test_unknown_preview quality/test_unknown_preview.cpp)
    target_include_directories(test_unknown_preview PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_unknown_preview PRIVATE ${OpenCV_LIBS})
    add_test(NAME unknown_preview COMMAND test_unknown_preview)
    add_executable(test_map_input quality/test_map_input.cpp)
    target_include_directories(test_map_input PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME map_input COMMAND test_map_input)
    add_executable(test_rle_zone_geometry quality/test_rle_zone_geometry.cpp)
    target_link_libraries(test_rle_zone_geometry PRIVATE mapannotator_core)
    add_test(NAME rle_zone_geometry COMMAND test_rle_zone_geometry)
    add_executable(test_observed_free quality/test_observed_free.cpp)
    target_link_libraries(test_observed_free PRIVATE mapannotator_core)
    add_test(NAME observed_free COMMAND test_observed_free)
    add_executable(test_rle_portals quality/test_rle_portals.cpp)
    target_link_libraries(test_rle_portals PRIVATE mapannotator_core)
    add_test(NAME rle_portals COMMAND test_rle_portals)
    add_executable(test_geometric_zone_types quality/test_geometric_zone_types.cpp)
    target_link_libraries(test_geometric_zone_types PRIVATE mapannotator_core)
    add_test(NAME geometric_zone_types COMMAND test_geometric_zone_types)
    set_tests_properties(geometric_zone_types PROPERTIES
        ENVIRONMENT "MAPANNOTATOR_RULES_PATH=${CMAKE_CURRENT_SOURCE_DIR}/config/rules.yaml")
    add_executable(test_metric_graph quality/test_metric_graph.cpp)
    target_link_libraries(test_metric_graph PRIVATE mapannotator_core)
    add_test(NAME metric_graph COMMAND test_metric_graph)
    set_tests_properties(metric_graph PROPERTIES ENVIRONMENT "MAPANNOTATOR_RULES_PATH=${CMAKE_CURRENT_SOURCE_DIR}/config/rules.yaml")
    if(MAPANNOTATOR_PYTHON3_EXECUTABLE)
        add_test(NAME metric_json COMMAND ${MAPANNOTATOR_PYTHON3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/quality/check_metric_json.py $<TARGET_FILE:test_metric_graph>)
        set_tests_properties(metric_json PROPERTIES ENVIRONMENT "MAPANNOTATOR_RULES_PATH=${CMAKE_CURRENT_SOURCE_DIR}/config/rules.yaml")
    endif()
    add_executable(test_map_pipeline quality/test_map_pipeline.cpp)
    target_link_libraries(test_map_pipeline PRIVATE mapannotator_core)
    add_test(NAME map_pipeline COMMAND test_map_pipeline)
    add_executable(test_map_geometry quality/test_map_geometry.cpp)
    target_include_directories(test_map_geometry PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_map_geometry PRIVATE ${OpenCV_LIBS})
    add_test(NAME map_geometry COMMAND test_map_geometry)
    add_executable(test_disconnected_rooms quality/test_disconnected_rooms.cpp)
    target_include_directories(test_disconnected_rooms PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_disconnected_rooms PRIVATE ${OpenCV_LIBS} yaml-cpp)
    add_test(NAME disconnected_rooms COMMAND test_disconnected_rooms)
    add_executable(test_zone_filters quality/test_zone_filters.cpp)
    target_include_directories(test_zone_filters PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_zone_filters PRIVATE mapannotator_core)
    add_test(NAME zone_filters COMMAND test_zone_filters)
endif()

if(MAPANNOTATOR_BUILD_ROS2)
    ament_package()
endif()
