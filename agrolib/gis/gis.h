#ifndef GIS_H
#define GIS_H

    #include <vector>
    #include <string>

    #ifndef CRIT3DCOLOR_H
        #include "color.h"
    #endif
    #ifndef CRIT3DDATE_H
        #include "crit3dDate.h"
    #endif
    #ifndef STATISTICS_H
        #include "statistics.h"
    #endif

    enum operationType {operationMin, operationMax, operationSum, operationSubtract, operationProduct, operationDivide};

    namespace gis
    {
        class  Crit3DPixel {
        public:
            int x;
            int y;
            Crit3DPixel();
            Crit3DPixel(int _x, int _y);
        };

        class Crit3DRasterHeader;
        class Crit3DLatLonHeader;

        class  Crit3DUtmPoint {
        public:
            double x;
            double y;

            Crit3DUtmPoint();
            Crit3DUtmPoint(double _x, double _y);

            void initialize();
            bool isInsideGrid(const Crit3DRasterHeader& myGridHeader) const;
        };

        class  Crit3DGeoPoint {
        public:
            double latitude;
            double longitude;

            Crit3DGeoPoint();
            Crit3DGeoPoint(double lat, double lon);

            bool isInsideGrid(const Crit3DLatLonHeader& latLonHeader) const;
        };


        class  Crit3DPoint {
        public:
            Crit3DUtmPoint utm;
            double z;

            Crit3DPoint();
            Crit3DPoint(double utmX, double utmY, double _z);
        };


        class  Crit3DOutputPoint : public gis::Crit3DPoint
        {
        public:
            Crit3DOutputPoint();

            std::string id;
            double latitude;
            double longitude;

            bool active;
            bool selected;

            float currentValue;

            void initialize(const std::string& _id, bool isActive, double _latitude, double _longitude,
                            double _z, int zoneNumber);
        };


        class Crit3DGisSettings
        {
        public:
            Crit3DGeoPoint startLocation;
            int utmZone;
            bool isUTC;
            int timeZone;

            Crit3DGisSettings();
            void initialize();
        };


        class Crit3DLatLonHeader
        {
        public:
            int nrRows;
            int nrCols;
            int nrBytes;
            double dx, dy;
            float flag;
            Crit3DGeoPoint llCorner;

            Crit3DLatLonHeader();
        };


        class Crit3DRasterHeader
        {
        public:
            int nrRows;
            int nrCols;
            int nrBytes;

            float flag;

            double cellSize;
            double invCellSize;

            Crit3DUtmPoint llCorner;

            Crit3DRasterHeader();

            bool isEqualTo(const Crit3DRasterHeader& myHeader);

        private:

        };


        bool operator == (const Crit3DRasterHeader& myHeader1, const Crit3DRasterHeader& myHeader2);


        class  Crit3DRasterCell {
        public:
            int row;
            int col;

            Crit3DRasterCell();
        };


        class Crit3DIndexGrid
        {
        public:
            Crit3DRasterHeader header;
            std::vector<std::vector<long>> value;

            Crit3DIndexGrid() {}

            void initializeGrid();
            void initializeGrid(const Crit3DRasterHeader& initHeader);
            long getValueFromRowCol(int row, int col) const;
            bool isOutOfGrid(int row, int col) const;
        };


        class Crit3DRasterGrid
        {
        public:
            Crit3DRasterHeader header;
            Crit3DColorScale colorScale;
            float** value;

            float minimum, maximum;
            bool isLoaded;
            Crit3DTime mapTime;

            Crit3DRasterGrid();
            ~Crit3DRasterGrid();

            void clear();
            void initialize();
            void emptyGrid();

            Crit3DRasterGrid(const Crit3DRasterGrid&) = delete;
            Crit3DRasterGrid& operator=(const Crit3DRasterGrid&) = delete;

            bool initializeGrid(float initValue);
            bool initializeGrid(const Crit3DRasterGrid& initGrid);
            bool initializeGrid(const Crit3DRasterHeader& initHeader);
            bool initializeGrid(const Crit3DLatLonHeader& latLonHeader);
            bool initializeGrid(const Crit3DRasterGrid& initGrid, float initValue);

            void setConstantValue(float constantValue);

            Crit3DUtmPoint utmPoint(int myRow, int myCol) const;
            void getXY(int myRow, int myCol, double &x, double &y) const;
            void getRowCol(double x, double y, int& row, int& col) const;

            Crit3DPoint getCenter() const;
            Crit3DGeoPoint getCenterLatLon(const Crit3DGisSettings &gisSettings) const;

            bool copyGrid(const Crit3DRasterGrid& initGrid);

            bool setConstantValueWithBase(float initValue, const Crit3DRasterGrid& initGrid);

            bool isOutOfGrid(int row, int col) const;
            bool isFlag(int myRow, int myCol) const;
            float getValueFromRowCol(int myRow, int myCol) const;
            float getValueFromXY(double x, double y) const;

            Crit3DTime getMapTime() const;
            void setMapTime(const Crit3DTime &value);
        };


        class Crit3DEllipsoid
        {
        public:
            double equatorialRadius;
            double eccentricitySquared;

            Crit3DEllipsoid();
        };

        float computeDistance(int x1, int y1, int x2, int y2);
        float computeDistance(float x1, float y1, float x2, float y2);
        double computeDistance(double x1, double y1, double x2, double y2);

        double computeDistancePoint(Crit3DUtmPoint *p0, Crit3DUtmPoint *p1);

        std::vector<float> computeEuclideanDistanceStation2Area(const std::vector<std::vector<int>>& cells,
                                                                const std::vector<std::vector<int>>& stations);
        std::vector<int> computeManhattanDistanceStation2Area(const std::vector<std::vector<int>>& cells,
                                                               const std::vector<std::vector<int>>& stations);

        bool updateMinMaxRasterGrid(Crit3DRasterGrid *rasterGrid);
        void convertFlagToNodata(Crit3DRasterGrid& myGrid);

        bool updateColorScale(Crit3DRasterGrid* rasterGrid, int row0, int col0, int row1, int col1);

        void getRowColFromXY(const Crit3DRasterHeader& myHeader, double x, double y, int *row, int *col);
        void getRowColFromXY(const Crit3DRasterHeader& myHeader, double x, double y, int& row, int& col);
        void getRowColFromXY(const Crit3DRasterHeader& myHeader, const Crit3DUtmPoint& p, int *row, int *col);
        void getRowColFromXY(const Crit3DRasterHeader& myHeader, const Crit3DUtmPoint& p, Crit3DRasterCell* v);

        void getRowColFromLonLat_zeroSouth(const Crit3DLatLonHeader& myHeader, double lon, double lat, int *row, int *col);

        void getRowColFromLatLon(const Crit3DLatLonHeader &latLonHeader, const Crit3DGeoPoint& p, int *myRow, int *myCol);

        bool isOutOfGridRowCol(int myRow, int myCol, const Crit3DRasterGrid &rasterGrid);
        bool isOutOfGridRowCol(int row, int col, const Crit3DRasterHeader& header);
        bool isOutOfGridXY(double x, double y, const Crit3DRasterHeader& header);

        bool isOutOfGridRowCol(int row, int col, const Crit3DLatLonHeader &header);

        void getUtmXYFromRowColSinglePrecision(const Crit3DRasterGrid& rasterGrid, int myRow, int myCol,float* myX,float* myY);
        void getUtmXYFromRowColSinglePrecision(const Crit3DRasterHeader& myHeader, int myRow, int myCol,float* myX,float* myY);
        void getUtmXYFromRowCol(const Crit3DRasterHeader& myHeader,int myRow, int myCol, double* myX, double* myY);
        void getUtmXYFromRowCol(Crit3DRasterHeader *myHeader, int row, int col, double* myX, double* myY);

        void getLatLonFromRowCol(const Crit3DLatLonHeader &latLonHeader, int myRow, int myCol, double* lat, double* lon);
        void getLatLonFromRowCol(const Crit3DLatLonHeader &latLonHeader, const Crit3DRasterCell& v, Crit3DGeoPoint* p);
        float getValueFromXY(const Crit3DRasterGrid& rasterGrid, double x, double y);
        float getValueFromUTMPoint(const Crit3DRasterGrid& rasterGrid, const Crit3DUtmPoint &utmPoint);

        bool isMinimum(const Crit3DRasterGrid& rasterGrid, bool isStrictMinumum, int row, int col);
        bool isMaximum(const Crit3DRasterGrid& myGrid, bool isStrictMaximum, int row, int col);
        bool isMinimumOrNearMinimum(const Crit3DRasterGrid& rasterGrid, int row, int col);

        bool isBoundary(const Crit3DRasterGrid& rasterGrid, int row, int col);
        bool isBoundaryRunoff(const Crit3DIndexGrid& rasterRef, const Crit3DRasterGrid& dtm,
                              const Crit3DRasterGrid &aspectMap, const Crit3DRasterGrid &slopeMap, int row, int col);

        void getLatLonFromUtm(const Crit3DGisSettings& gisSettings, double utmX,double utmY, double *myLat, double *myLon);
        void getLatLonFromUtm(const Crit3DGisSettings& gisSettings, const Crit3DUtmPoint& utmPoint, Crit3DGeoPoint& geoPoint);

        void getUtmFromLatLon(int zoneNumber, const Crit3DGeoPoint& geoPoint, Crit3DUtmPoint* utmPoint);
        void getUtmFromLatLon(const Crit3DGisSettings& gisSettings, double latitude, double longitude, double *utmX, double *utmY);

        void latLonToUtm(double lat, double lon,double *utmEasting,double *utmNorthing,int *zoneNumber);
        void latLonToUtmForceZone(int zoneNumber, double lat, double lon, double *utmEasting, double *utmNorthing);
        void utmToLatLon(int zoneNumber, double referenceLat, double utmEasting, double utmNorthing, double *lat, double *lon);
        bool isValidUtmTimeZone(int utmZone, int timeZone);

        bool openRaster(const std::string fileName, Crit3DRasterGrid *rasterGrid, int currentUtmZone, std::string &errorStr);

        bool readEsriGridFlt(const std::string &fileName, Crit3DRasterGrid* rasterGrid, std::string &errorStr);
        bool readEsriGridAscii(const std::string &fileName, gis::Crit3DRasterGrid *rasterGrid, std::string &errorStr);

        bool readEsriGridBil(const std::string& fileName, Crit3DRasterGrid* rasterGrid, int currentUtmZone, std::string& errorStr);
        bool readEnviGrid(const std::string fileName, Crit3DRasterGrid* rasterGrid, int currentUtmZone, std::string &errorStr);

        bool writeEsriGrid(const std::string &fileName, Crit3DRasterGrid *rasterGrid, std::string &errorStr);
        bool writeEnviGrid(std::string fileName, int utmZone, Crit3DRasterGrid *rasterGrid, std::string &errorStr);

        bool mapAlgebra(Crit3DRasterGrid* myMap1, Crit3DRasterGrid* myMap2, Crit3DRasterGrid *outputMap, operationType myOperation);
        bool mapAlgebra(Crit3DRasterGrid* myMap1, float myValue, Crit3DRasterGrid *outputMap, operationType myOperation);

        bool prevailingMap(const Crit3DRasterGrid& inputMap,  Crit3DRasterGrid *outputMap);
        float prevailingValue(const std::vector<float> &valueList);

        bool clipRasterWithRaster(const Crit3DRasterGrid* refRaster, const Crit3DRasterGrid* maskRaster, Crit3DRasterGrid* outputRaster);

        bool replaceRasterValues(const Crit3DRasterGrid* refRaster, const Crit3DRasterGrid* maskRaster, Crit3DRasterGrid* outputRaster);

        bool cropRaster(const Crit3DRasterGrid *inputRaster, Crit3DRasterGrid *outputRaster,
                        int zoneNumber, const Crit3DGeoPoint &topLeft, const Crit3DGeoPoint &bottomRight);

        bool computeLatLonMaps(const gis::Crit3DRasterGrid& rasterGrid,
                               gis::Crit3DRasterGrid* latMap, gis::Crit3DRasterGrid* lonMap,
                               const gis::Crit3DGisSettings& gisSettings);

        bool computeSlopeAspectMaps(const gis::Crit3DRasterGrid& dem,
                               gis::Crit3DRasterGrid* slopeMap, gis::Crit3DRasterGrid* aspectMap);

        bool getGeoExtentsFromUTMHeader(const Crit3DGisSettings& mySettings,
                                        const Crit3DRasterHeader &utmHeader, Crit3DLatLonHeader &latLonHeader);

        bool getUtmExtentsFromLatLonHeader(const Crit3DGisSettings& mySettings, double cellSize,
                                           Crit3DRasterHeader &utmHeader, const Crit3DLatLonHeader &latLonHeader);

        double getUtmCellSizeFromLatLonHeader(const Crit3DGisSettings& mySettings, const Crit3DLatLonHeader &latLonHeader);

        float topographicDistance(double x1, double y1, float z1, double x2, double y2, float z2, double distance,
                                   const gis::Crit3DRasterGrid& dem);

        bool computeTopographicDistanceMap(const Crit3DPoint &myPoint, const gis::Crit3DRasterGrid& dem,
                                           Crit3DRasterGrid* myMap);

        bool computeTopographicDistanceMap_new(const Crit3DPoint& myPoint, const gis::Crit3DRasterGrid& dem,
                                               Crit3DRasterGrid* myMap);

        double closestDistanceFromGrid(const Crit3DPoint& myPoint, const gis::Crit3DRasterGrid& dem);

        bool compareGrids(const gis::Crit3DRasterGrid& first, const gis::Crit3DRasterGrid& second);

        bool resampleGrid(const gis::Crit3DRasterGrid& oldGrid, gis::Crit3DRasterGrid* newGrid,
                          const gis::Crit3DRasterHeader& newHeader, aggregationMethod elab, float threshold);

        bool temporalYearlyInterpolation(const gis::Crit3DRasterGrid& firstGrid, const gis::Crit3DRasterGrid& secondGrid,
                                         int myYear, float minValue, float maxValue, gis::Crit3DRasterGrid* outGrid);

        bool rasterSummary(const Crit3DRasterGrid *myGrid, int &nrValids, float &avgValue, std::string &errorStr);

        bool deleteRangeOfValuesRaster(const Crit3DRasterGrid *refRaster, float minValue, float maxValue, gis::Crit3DRasterGrid* outputRaster);

        float getNeighboursMinimumValue(const Crit3DRasterGrid& raster, int row, int col);

        bool resizeRasterCutEmptyFrame(const Crit3DRasterGrid *inputRaster, Crit3DRasterGrid *outputRaster, std::string &errorStr);

        bool computeWaterRunoffPath(const Crit3DRasterGrid& inputRaster, Crit3DRasterGrid& outputRaster, double xStart, double yStart);

        bool writeEsriGridHeader(const std::string &fileName, const Crit3DRasterHeader& header, std::string &errorStr);

        bool writeEsriGridFlt(const std::string &fileName, Crit3DRasterGrid* myGrid, std::string &errorStr);

        bool readRasterFloatData(const std::string &fileName, Crit3DRasterGrid *rasterGrid, std::string &errorStr);

        std::vector<int> extractUniqueValues(const Crit3DRasterGrid& raster);

        long countValidCells(const gis::Crit3DRasterGrid& grid);
    }


#endif // GIS_H
