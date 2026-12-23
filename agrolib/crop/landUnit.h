#ifndef LANDUNIT_H
#define LANDUNIT_H

    #include <map>
    #include <string>

    enum landUseTypeList {LANDUSE_BARESOIL, LANDUSE_FALLOW, LANDUSE_HERBACEOUS, LANDUSE_HORTICULTURAL, LANDUSE_GRASS,
                           LANDUSE_ORCHARD, LANDUSE_FOREST, LANDUSE_URBAN, LANDUSE_ROAD, LANDUSE_WATERBODIES};

    inline const std::map<std::string, landUseTypeList> MapLandUseFromString = {
        { "BARE", LANDUSE_BARESOIL },
        { "FALLOW", LANDUSE_FALLOW },
        { "HERBACEOUS", LANDUSE_HERBACEOUS },
        { "HORTI", LANDUSE_HORTICULTURAL },
        { "GRASS", LANDUSE_GRASS },
        { "ORCHARD", LANDUSE_ORCHARD },
        { "FOREST", LANDUSE_FOREST },
        { "URBAN", LANDUSE_URBAN },
        { "ROAD", LANDUSE_ROAD },
        { "WATER", LANDUSE_WATERBODIES },
        };

    class Crit3DLandUnit
    {
    public:
        int id;

        std::string name;
        std::string description;
        std::string idCrop;
        std::string idLandUse;
        landUseTypeList landUseType;

        double roughness;            // Gauckler-Manning roughness coefficient [s m-1/3]
        double pond;                 // surface pond (immobilized water) [m]

        Crit3DLandUnit()
        {
            id = 0;

            name = "DEFAULT";
            description = "Default land use";
            idCrop = "FALLOW";
            idLandUse = "FALLOW";
            landUseType = LANDUSE_FALLOW;

            roughness = 0.05;
            pond = 0.002;
        }
    };


#endif // LANDUNIT_H
