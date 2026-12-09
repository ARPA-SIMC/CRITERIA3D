#ifndef METEOGRID_H
#define METEOGRID_H

    #include "meteoPoint.h"
    #include "gis.h"

    #define GRID_MIN_COVERAGE 0

    class Crit3DMeteoGridStructure
    {
        public:
            Crit3DMeteoGridStructure();

            const gis::Crit3DLatLonHeader& header() const
            { return _header; }

            void setHeader(const gis::Crit3DLatLonHeader &header)
            { _header = header; }

            const std::string& name() const
            { return _name; }

            void setName(const std::string &name)
            { _name = name; }

            int dataType() const
            { return _dataType; }

            void setDataType(int dataType)
            { _dataType = dataType; }

            bool isRegular() const
            { return _isRegular; }

            void setIsRegular(bool isRegular)
            { _isRegular = isRegular; }

            bool isTIN() const
            { return _isTIN; }

            void setIsTIN(bool isTIN)
            { _isTIN = isTIN; }

            bool isUTM() const
            { return _isUTM; }

            void setIsUTM(bool isUTM)
            { _isUTM = isUTM; }

            bool isLoaded() const
            { return _isLoaded; }

            void setIsLoaded(bool isLoaded)
            { _isLoaded = isLoaded; }

            bool isFixedFields() const
            { return _isFixedFields; }

            void setIsFixedFields(bool isFixedFields)
            { _isFixedFields = isFixedFields; }

            bool isEnsemble() const
            { return _isEnsemble; }

            void setIsEnsemble(bool isEnsemble)
            { _isEnsemble = isEnsemble; }

            int nrMembers() const
            { return _nrMembers; }

            int nrRow() const
            { return _header.nrRows; }

            int nrCol() const
            { return _header.nrCols; }

            void setNrMembers(int nrMembers)
            { _nrMembers = nrMembers; }

    private:
            std::string _name;
            gis::Crit3DLatLonHeader _header;

            int _dataType = 0;

            bool _isRegular = false;
            bool _isTIN = false;
            bool _isUTM = false;
            bool _isLoaded = false;
            bool _isEnsemble = false;
            int  _nrMembers = 0;
            bool _isFixedFields = false;
    };


    class Crit3DMeteoGrid
    {
        public:
            gis::Crit3DRasterGrid dataMeteoGrid;

            Crit3DMeteoGrid();
            ~Crit3DMeteoGrid();

            Crit3DMeteoGrid(const Crit3DMeteoGrid&) = delete;
            Crit3DMeteoGrid& operator = (const Crit3DMeteoGrid&) = delete;

            const Crit3DMeteoGridStructure& gridStructure() const
            { return _gridStructure; }

            void setGridStructure(const Crit3DMeteoGridStructure &gridStructure)
            { _gridStructure = gridStructure; }

            bool isHourlyDataAvailable() const
            { return _isHourlyDataAvailable; }

            void setIsHourlyDataAvailable(bool value)
            { _isHourlyDataAvailable = value; }

            bool isDailyDataAvailable() const
            { return _isDailyDataAvailable; }

            void setIsDailyDataAvailable(bool value)
            { _isDailyDataAvailable = value; }

            bool isMonthlyDataAvailable() const
            { return _isMonthlyDataAvailable; }

            void setIsMonthlyDataAvailable(bool value)
            { _isMonthlyDataAvailable = value; }

            bool getIsElabValue() const
            { return _isElabValue; }

            void setIsElabValue(bool isElabValue)
            { _isElabValue = isElabValue; }

            bool isAggregationDefined() const
            { return _isAggregationDefined; }

            void setIsAggregationDefined(bool isAggregationDefined)
            { _isAggregationDefined = isAggregationDefined; }

            Crit3DDate firstDate() const
            { return _firstDate; }

            void setFirstDate(const Crit3DDate &firstDate)
            { _firstDate = firstDate; }

            Crit3DDate lastDate() const
            { return _lastDate; }

            void setLastDate(const Crit3DDate &lastDate)
            { _lastDate = lastDate; }

            gis::Crit3DGisSettings getGisSettings() const
            { return _gisSettings; }

            void setGisSettings(const gis::Crit3DGisSettings &gisSettings)
            { _gisSettings = gisSettings; }

            void setActive(unsigned int row, unsigned int col, bool isActive)
            { _meteoPoints[row][col]->active = isActive; }

            const std::vector<std::vector<Crit3DMeteoPoint *> > &meteoPoints() const;
            void setMeteoPoints(const std::vector<std::vector<Crit3DMeteoPoint *> > &meteoPoints);

            Crit3DMeteoPoint &getMeteoPoint(unsigned row, unsigned col) const;
            Crit3DMeteoPoint *meteoPointPointer(unsigned row, unsigned col) const;

            bool createRasterGrid();
            void fillMeteoRaster();
            void fillMeteoRasterNoData();
            void fillMeteoRasterElabValue();
            void fillMeteoRasterAnomalyValue();
            void fillMeteoRasterAnomalyPercValue();
            void fillMeteoRasterClimateValue();

            void initMeteoPoints(int nRow, int nCol);

            void fillMeteoPoint(unsigned int row, unsigned int col, const std::string &code, const std::string &name,
                                const std::string &dataset, int height, bool active, double &utmx, double &utmy);
            void fillCurrentDailyValue(Crit3DDate date, meteoVariable variable, Crit3DMeteoSettings *meteoSettings);
            void fillCurrentHourlyValue(Crit3DDate date, int hour, int minute, meteoVariable variable);
            void fillCurrentMonthlyValue(Crit3DDate date, meteoVariable variable);

            bool findMeteoPointFromId(unsigned *row, unsigned *col, const std::string &code);
            bool existsMeteoPointFromId(const std::string& id);

            bool isMeteoPointActive(int row, int col) const;
            bool getMeteoPointActiveId(int row, int col, std::string &id) const;

            bool getLatFromId(std::string id, double* lat);
            bool getLatLonFromId(std::string id, double* lat, double* lon);
            bool getXYZFromId(std::string id, double* x, double* y, double* z);
            bool getIdFromLatLon(double lat, double lon, std::string* id);
            bool findFirstActiveMeteoPoint(std::string* id, int* row, int* col);
            bool isActiveMeteoPointFromId(const std::string &id);

            bool initializeData(Crit3DDate dateIni, Crit3DDate dateFin, bool isHourly, bool isDaily, bool isMonthly);
            void emptyGridData(Crit3DDate dateIni, Crit3DDate dateFin);
            void findGridAggregationPoints(gis::Crit3DRasterGrid* myDEM);
            void assignCellAggregationPoints(unsigned row, unsigned col, gis::Crit3DRasterGrid* myDEM, bool excludeNoData);

            void spatialAggregateMeteoGrid(meteoVariable myVar, frequencyType freq, const Crit3DDate& date,
                                           int  hour, int minute, gis::Crit3DRasterGrid* myDEM,
                                           gis::Crit3DRasterGrid *myRaster, aggregationMethod aggrMethod);

            bool updateCurrentValue(meteoVariable myVar, const Crit3DDate &myDate, int myHour, int myMinute);

            double spatialAggregateMeteoGridPoint(const Crit3DMeteoPoint& myPoint, aggregationMethod aggrMethod);

            void assignGridProxyValues(gis::Crit3DRasterGrid* myRaster);
            void assignCellProxyValues(unsigned row, unsigned col, gis::Crit3DRasterGrid* myRaster, bool excludeNoData);

            void assignGridGlocalWeightValues(gis::Crit3DRasterGrid* myRaster, int areaIndex);
            double computeAggrCellGlocalWeightValue(unsigned row, unsigned col, gis::Crit3DRasterGrid* myRaster, bool excludeNoData);

            void saveRowColfromZone(gis::Crit3DRasterGrid* zoneGrid, std::vector<std::vector<int> > &meteoGridRow, std::vector<std::vector<int> > &meteoGridCol);

            void computeRelativeHumidityFromTd(const Crit3DDate myDate, const int myHour);
            void computeWindVectorHourly(const Crit3DDate myDate, const int myHour);
            void fixDailyThermalConsistency(const Crit3DDate myDate);
            void computeHourlyDerivedVar(Crit3DTime dateTime, meteoVariable myVar, bool useNetRad);
            void computeDailyDerivedVar(Crit3DDate date, meteoVariable myVar, Crit3DMeteoSettings &meteoSettings);

    private:
            Crit3DMeteoGridStructure _gridStructure;
            std::vector<std::vector<Crit3DMeteoPoint*> > _meteoPoints;
            gis::Crit3DGisSettings _gisSettings;

            bool _isAggregationDefined;
            Crit3DDate _firstDate;
            Crit3DDate _lastDate;
            bool _isElabValue;

            bool _isHourlyDataAvailable = false;
            bool _isDailyDataAvailable = false;
            bool _isMonthlyDataAvailable = false;

            void deleteMeteoPoints();
    };


#endif // METEOGRID_H
