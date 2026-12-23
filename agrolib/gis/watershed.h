#ifndef WATERSHED_H
#define WATERSHED_H

    #include "gis.h"

    namespace gis
    {
        // ------- OLD CODE ----------------------------------------------------------------
        bool extractBasin_old(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                          double xClosure, double yClosure, std::string &errorStr);

        bool extractBasin_singleStep(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                                     double xClosure, double yClosure, std::string& errorStr);

        bool cleanBasin_simple(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                               double xClosure, double yClosure);

        bool removeDisconnectedAreas(Crit3DRasterGrid& basinRaster, int rowClosure, int colClosure);

        bool addTerrainDepressions(const Crit3DRasterGrid& dem, Crit3DRasterGrid& basinRaster);
        // ---------------------------------------------------------------------------------

        bool extractBasin(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                    double xClosure, double yClosure, int snapRadius, std::string &errorStr);

        bool breachDepressions(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                               float maxBreachDepth, int maxBreachLength, float minElevation,
                               Crit3DRasterGrid* breachMap,
                               int& nrBreached, int& nrNotBreached, std::string& errorStr);
    }


#endif // WATERSHED_H
