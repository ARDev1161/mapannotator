#pragma once
/*-----------------------------------------------------------------------------
 *  zoneconfig.h
 *
 *  Enumerates all semantic zone classes used by the segmentation pipeline and
 *  provides helper predicates for quick category checks.
 *---------------------------------------------------------------------------*/
//#include <cstdint>
//#include <string>
#include "typeregistry.h"

/**
 * @brief A collection of geometric features extracted from a zone.
 */
struct ZoneFeatures
{
    double A;       ///< area  (m²)
    double P;       ///< perimeter (m)
    double C;       ///< compactness
    double AR;      ///< aspect ratio
    int    N;       ///< neighbours
    double w_avg;   ///< average passage width
    double w_min;   ///< minimum observed passage width
    double L=0.;    ///< oriented bounding rectangle length (m)
    double W=0.;    ///< oriented bounding rectangle width (m)
    int D=0;        ///< separate physical openings, not unique neighbours
    double S=0.;    ///< longitudinal portal-centre spread / rectangle length
    double T=0.;    ///< transverse portal-centre spread / rectangle width
    double B=0.;    ///< third-largest connected zone area / this zone area
    // … add more if needed
};

namespace mapping {


///* -------- helper predicates ---------------------------------------------- */
//constexpr bool isPassage(ZoneType t) noexcept
//{
//    return t == ZoneType::Corridor ||
//           t == ZoneType::NarrowConnector ||
//           t == ZoneType::DoorArea;
//}
//constexpr bool isRoom(ZoneType t) noexcept
//{
//    return t == ZoneType::LivingRoomOfficeBedroom ||
//           t == ZoneType::StorageUtility ||
//           t == ZoneType::Sanitary ||
//           t == ZoneType::Kitchenette;
//}
//constexpr bool isOpenSpace(ZoneType t) noexcept
//{
//    return t == ZoneType::HallVestibule ||
//           t == ZoneType::AtriumLobby;
//}
//constexpr bool isTransitional(ZoneType t) noexcept
//{
//    return t == ZoneType::Staircase ||
//           t == ZoneType::ElevatorZone;
//}

} // namespace mapping
