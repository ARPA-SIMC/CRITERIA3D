/*!
    \file gis.cpp

    \abstract Gis structures and functions

    \copyright
    This file is part of CRITERIA3D.
    CRITERIA3D has been developed by ARPAE Emilia-Romagna.

    CRITERIA3D is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    CRITERIA3D is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public License
    along with CRITERIA3D.  If not, see <http://www.gnu.org/licenses/>.

    \authors
    Fausto Tomei ftomei@arpae.it
    Gabriele Antolini gantolini@arpae.it
*/

#include <cmath>
#include <vector>
#include <algorithm>
#include <set>
#include <unordered_set>
#include <limits>
#include <climits>

#include "commonConstants.h"
#include "basicMath.h"
#include "statistics.h"
#include "gis.h"

namespace gis
{
    Crit3DEllipsoid::Crit3DEllipsoid()
    {
        /*!  WGS84 */
        this->equatorialRadius = 6378137.0 ;
        this->eccentricitySquared = 6.69437999014E-03;
    }

    void Crit3DGisSettings::initialize()
    {
        startLocation.latitude = 44.501;
        startLocation.longitude = 11.329;
        utmZone = 32;
        timeZone = 1;
        isUTC = true;
    }

    Crit3DGisSettings::Crit3DGisSettings()
    {
        initialize();
    }

    Crit3DPixel::Crit3DPixel()
    {
        this->x = 0;
        this->y = 0;
    }

    Crit3DPixel::Crit3DPixel(int x0, int y0)
    {
        this->x = x0;
        this->y = y0;
    }

    Crit3DRasterCell::Crit3DRasterCell()
    {
        this->row = NODATA;
        this->col = NODATA;
    }

    Crit3DUtmPoint::Crit3DUtmPoint()
    {
        this->initialize();
    }

    void Crit3DUtmPoint::initialize()
    {
        this->x = NODATA;
        this->y = NODATA;
    }


    Crit3DOutputPoint::Crit3DOutputPoint()
    {
        this->id = "";
        this->latitude = NODATA;
        this->longitude = NODATA;
        this->active = false;
        this->selected = false;
        this->currentValue = NODATA;
    }

    void Crit3DOutputPoint::initialize(const std::string& _id, bool isActive, double _latitude, double _longitude,
                                  double _z, int zoneNumber)
    {
        this->id = _id;
        this->latitude = _latitude;
        this->longitude = _longitude;
        this->z = _z;
        this->active = isActive;
        gis::latLonToUtmForceZone(zoneNumber, latitude, longitude, &(utm.x), &(utm.y));
    }


    Crit3DUtmPoint::Crit3DUtmPoint(double _x, double _y)
    {
        this->x = _x;
        this->y = _y;
    }

    Crit3DGeoPoint::Crit3DGeoPoint()
    {
        this->latitude = NODATA;
        this->longitude = NODATA;
    }

    Crit3DGeoPoint::Crit3DGeoPoint(double lat, double lon)
    {
        this->latitude = lat;
        this->longitude = lon;
    }

    bool Crit3DUtmPoint::isInsideGrid(const Crit3DRasterHeader& myGridHeader) const
    {
        return (x >= myGridHeader.llCorner.x
                && x < myGridHeader.llCorner.x + (myGridHeader.nrCols * myGridHeader.cellSize)
                && y >= myGridHeader.llCorner.y
                && y < myGridHeader.llCorner.y + (myGridHeader.nrRows * myGridHeader.cellSize));
    }

    bool Crit3DGeoPoint::isInsideGrid(const Crit3DLatLonHeader& latLonHeader) const
    {
        return (longitude >= latLonHeader.llCorner.longitude
                && longitude < latLonHeader.llCorner.longitude + (latLonHeader.nrCols * latLonHeader.dx)
                && latitude >= latLonHeader.llCorner.latitude
                && latitude < latLonHeader.llCorner.latitude + (latLonHeader.nrRows * latLonHeader.dy));
    }

    Crit3DPoint::Crit3DPoint()
    {
        this->utm.x = NODATA;
        this->utm.y = NODATA;
        this->z = NODATA;
    }

    Crit3DPoint::Crit3DPoint(double utmX, double utmY, double _z)
    {
        this->utm.x = utmX;
        this->utm.y = utmY;
        this->z = _z;
    }

    Crit3DRasterHeader::Crit3DRasterHeader()
    {
        nrRows = 0;
        nrCols = 0;
        nrBytes = 4;
        cellSize = NODATA;
        invCellSize = NODATA;
        flag = NODATA;
    }

    Crit3DLatLonHeader::Crit3DLatLonHeader()
    {
        nrRows = 0;
        nrCols = 0;
        nrBytes = 4;
        dx = NODATA;
        dy = NODATA;
        flag = NODATA;
    }

    bool operator == (const Crit3DRasterHeader& header1, const Crit3DRasterHeader& header2)
    {
        return (isEqual(header1.cellSize, header2.cellSize) && isEqual(header1.flag, header2.flag)
                && (fabs(header1.llCorner.x - header2.llCorner.x) < 0.01)
                && (fabs(header1.llCorner.y - header2.llCorner.y) < 0.01)
                && (header1.nrCols == header2.nrCols)
                && (header1.nrRows == header2.nrRows));
    }

    bool Crit3DRasterHeader::isEqualTo(const Crit3DRasterHeader& header)
    {
        return (isEqual(cellSize, header.cellSize) && isEqual(flag, header.flag)
                && (fabs(llCorner.x - header.llCorner.x) < 0.01)
                && (fabs(llCorner.y - header.llCorner.y) < 0.01)
                && (nrCols == header.nrCols)
                && (nrRows == header.nrRows));
    }


    /******************     INDEX GRID     ********************/

    long Crit3DIndexGrid::getValueFromRowCol(int row, int col) const
    {
        if (isOutOfGrid(row, col))
            return long(header.flag);
        else
            return value[row][col];
    }

    bool Crit3DIndexGrid::isOutOfGrid(int row, int col) const
    {
        return (row < 0 || row > (header.nrRows - 1) || col < 0 || col > header.nrCols - 1);
    }

    void Crit3DIndexGrid::initializeGrid()
    {
        value.resize(header.nrRows);
        for (int row = 0; row < header.nrRows; row++)
        {
            value[row].resize(header.nrCols);
            for (int col = 0; col < header.nrCols; col++)
            {
                value[row][col] = long(header.flag);
            }
        } 
    }

    void Crit3DIndexGrid::initializeGrid(const Crit3DRasterHeader& initHeader)
    {
        value.clear();
        header = initHeader;
        initializeGrid();
    }


    /******************     RASTER GRID     ********************/

    Crit3DRasterGrid::Crit3DRasterGrid()
    {
        value = nullptr;

        initialize();
        mapTime.setNullTime();
    }

    void Crit3DRasterGrid::initialize()
    {
        minimum = NODATA;
        maximum = NODATA;

        header.nrRows = 0;
        header.nrCols = 0;
        header.nrBytes = 4;
        header.cellSize = NODATA;
        header.invCellSize = NODATA;
        header.llCorner.initialize();

        isLoaded = false;
    }


    Crit3DRasterGrid::~Crit3DRasterGrid()
    {
        clear();
    }


    void Crit3DRasterGrid::clear()
    {
        if (value != nullptr && header.nrRows > 0)
        {
            for (int row = 0; row < header.nrRows; row++)
                if (value[row] != nullptr)
                    delete [] value[row];

            delete [] value;
            value = nullptr;
        }

        initialize();
    }


    void Crit3DRasterGrid::emptyGrid()
    {
        setConstantValue(header.flag);
    }


    // warning: requires a clean grid
    // execute clear() and set the new header before to call this function
    bool Crit3DRasterGrid::initializeGrid(float initValue)
    {
        // check invCellSize
        if (header.cellSize > 0.0 && (isEqual(header.invCellSize, NODATA) || header.invCellSize <= 0.0))
            header.invCellSize = 1.0 / header.cellSize;

        const int nrRows = header.nrRows;
        const int nrCols = header.nrCols;

        if (nrRows <= 0 || nrCols <= 0)
            return false;

        try
        {
            value = new float*[nrRows]();       // () zero-initializes

            for (int row = 0; row < nrRows; ++row)
            {
                value[row] = new float[nrCols];

                // set init value
                for (int col = 0; col < nrCols; ++col)
                    value[row][col] = initValue;
            }
        }
        catch (const std::bad_alloc&)
        {
            clear();                            // Memory error: file too big
            return false;
        }

        minimum = initValue;
        maximum = initValue;
        isLoaded = true;

        return true;
    }


    void Crit3DRasterGrid::setConstantValue(float constantValue)
    {
        if (! value)
            return;

        const int nrRows = header.nrRows;
        const int nrCols = header.nrCols;

        for (int row = 0; row < nrRows; ++row)
        {
            for (int col = 0; col < nrCols; ++col)
                value[row][col] = constantValue;
        }

        minimum = constantValue;
        maximum = constantValue;
    }


    bool Crit3DRasterGrid::initializeGrid(const Crit3DRasterHeader& initHeader)
    {
        clear();

        header = initHeader;
        return initializeGrid(header.flag);
    }


    bool Crit3DRasterGrid::initializeGrid(const Crit3DLatLonHeader& latLonHeader)
    {
        clear();

        header.nrRows = latLonHeader.nrRows;
        header.nrCols = latLonHeader.nrCols;
        header.flag = latLonHeader.flag;
        header.llCorner.y = latLonHeader.llCorner.latitude;
        header.llCorner.x = latLonHeader.llCorner.longitude;

        // avg value (usually not used, this is a raster value container for a lat lon grid)
        header.cellSize = (latLonHeader.dx + latLonHeader.dy) * 0.5;
        header.invCellSize = 1.0 / header.cellSize;

        return initializeGrid(header.flag);
    }


    bool Crit3DRasterGrid::initializeGrid(const Crit3DRasterGrid& initGrid)
    {
        clear();
        header = initGrid.header;

        return initializeGrid(header.flag);
    }


    bool Crit3DRasterGrid::initializeGrid(const Crit3DRasterGrid& initGrid, float initValue)
    {
        clear();
        header = initGrid.header;
        return initializeGrid(initValue);
    }


    bool Crit3DRasterGrid::copyGrid(const Crit3DRasterGrid& initGrid)
    {
        if (! initGrid.isLoaded)
            return false;

        if (&initGrid == this)
            return true;

        clear();

        header = initGrid.header;
        colorScale = initGrid.colorScale;
        mapTime = initGrid.mapTime;

        if (! initializeGrid(header.flag))
            return false;

        for (int row = 0; row < header.nrRows; row++)
            for (int col = 0; col < header.nrCols; col++)
                    value[row][col] = initGrid.value[row][col];

        gis::updateMinMaxRasterGrid(this);

        isLoaded = true;
        return true;
    }


    bool Crit3DRasterGrid::setConstantValueWithBase(float initValue, const Crit3DRasterGrid& initGrid)
    {
        if (! isLoaded)
            return false;
        if (! compareGrids(*(this), initGrid))
            return false;

        minimum = initValue;
        maximum = initValue;

        for (int row = 0; row < header.nrRows; row++)
            for (int col = 0; col < header.nrCols; col++)
                if (! isEqual(initGrid.value[row][col], initGrid.header.flag))
                    value[row][col] = initValue;

        return gis::updateMinMaxRasterGrid(this);
    }


    Crit3DPoint Crit3DRasterGrid::getCenter() const
    {
        Crit3DPoint center;
        if (!isLoaded || value == nullptr || header.cellSize <= 0.0)
            return center;

        center.utm.x = header.llCorner.x + (header.nrCols * header.cellSize) * 0.5;
        center.utm.y = header.llCorner.y + (header.nrRows * header.cellSize) * 0.5;

        int row, col;
        getRowCol(center.utm.x, center.utm.y, row, col);
        center.z = isOutOfGrid(row, col) ? header.flag : double(value[row][col]);

        return center;
    }


    Crit3DGeoPoint Crit3DRasterGrid::getCenterLatLon(const Crit3DGisSettings &gisSettings) const
    {
        Crit3DGeoPoint geoCenter;
        Crit3DUtmPoint utmCenter = this->getCenter().utm;
        if (isEqual(utmCenter.x, NODATA) || isEqual(utmCenter.y, NODATA))
            return geoCenter;

        getLatLonFromUtm(gisSettings, utmCenter, geoCenter);
        return geoCenter;
    }


    /*!
     * \brief return X,Y of cell center
     * \param row
     * \param col
     * \return Crit3DUtmPoint pointer
     */
    Crit3DTime Crit3DRasterGrid::getMapTime() const
    {
        return mapTime;
    }

    void Crit3DRasterGrid::setMapTime(const Crit3DTime &value)
    {
        mapTime = value;
    }

    Crit3DUtmPoint Crit3DRasterGrid::utmPoint(int row, int col) const
    {
        const double x = header.llCorner.x + header.cellSize * (double(col) + 0.5);
        const double y = header.llCorner.y + header.cellSize * (double(header.nrRows - row) - 0.5);

        return Crit3DUtmPoint(x, y);
    }


    void Crit3DRasterGrid::getXY(int row, int col, double& x, double& y) const
    {
        x = header.llCorner.x + header.cellSize * (double(col) + 0.5);
        y = header.llCorner.y + header.cellSize * (double(header.nrRows - row) - 0.5);
    }

    // faster
    void Crit3DRasterGrid::getRowCol(double x, double y, int& row, int& col) const
    {
        const int r = static_cast<int>(floor((y - header.llCorner.y) * header.invCellSize));
        row = (header.nrRows - 1) - r;
        col = static_cast<int>(floor((x - header.llCorner.x) * header.invCellSize));
    }

    // faster
    bool Crit3DRasterGrid::isOutOfGrid(int row, int col) const
    {
        // it works because if row is < 0 it becomes a huge unsigned → out of range
        return (unsigned(row) >= unsigned(header.nrRows) ||
                unsigned(col) >= unsigned(header.nrCols));
    }

    bool Crit3DRasterGrid::isFlag(int row, int col) const
    {
        if (isOutOfGrid(row, col))
            return true;
        else
            return (isEqual(value[row][col], header.flag));
    }

    float Crit3DRasterGrid::getValueFromRowCol(int row, int col) const
    {
        if (!isLoaded || value == nullptr)
            return header.flag;

        if (unsigned(row) >= unsigned(header.nrRows) ||
            unsigned(col) >= unsigned(header.nrCols))
            return header.flag;

        return value[row][col];
    }

    float Crit3DRasterGrid::getValueFromXY(double x, double y) const
    {
        if (!isLoaded || value == nullptr)
            return header.flag;

        const int r = static_cast<int>(floor((y - header.llCorner.y) * header.invCellSize));
        const int row = (header.nrRows - 1) - r;
        const int col = static_cast<int>(floor((x - header.llCorner.x) * header.invCellSize));

        if (unsigned(row) >= unsigned(header.nrRows) ||
            unsigned(col) >= unsigned(header.nrCols))
            return header.flag;

        return value[row][col];
    }


    void convertFlagToNodata(Crit3DRasterGrid& myGrid)
    {
        if (isEqual(myGrid.header.flag, NODATA))
            return;

        for (int row = 0; row < myGrid.header.nrRows; row++)
        {
            for (int col = 0; col < myGrid.header.nrCols; col++)
            {
                if (isEqual(myGrid.value[row][col], myGrid.header.flag))
                {
                    myGrid.value[row][col] = NODATA;
                }
            }
        }

        myGrid.header.flag = NODATA;
    }


    bool updateMinMaxRasterGrid(Crit3DRasterGrid* myGrid)
    {
        int nRows = myGrid->header.nrRows;
        int nCols = myGrid->header.nrCols;
        float flag = myGrid->header.flag;

        bool isFirstValue = true;
        float minimum = NODATA;
        float maximum = NODATA;

        for (int row = 0; row < nRows; row++)
        {
            float* rowPtr = myGrid->value[row];
            for (int col = 0; col < nCols; col++)
            {
                float value = rowPtr[col];
                if (!isEqual(value, flag) && !isEqual(value, NODATA))
                {
                    if (isFirstValue)
                    {
                        minimum = maximum = value;
                        isFirstValue = false;
                    }
                    else
                    {
                        if (value < minimum) minimum = value;
                        else if (value > maximum) maximum = value;
                    }
                }
            }
        }

        /*!  no values */
        if (isFirstValue)
            return false;

        myGrid->maximum = maximum;
        myGrid->minimum = minimum;

        if (! myGrid->colorScale.isFixedRange())
        {
            myGrid->colorScale.setRange(minimum, maximum);
        }

        return true;
    }


    bool updateColorScale(Crit3DRasterGrid* myGrid, int row0, int col0, int row1, int col1)
    {
        float minimum = NODATA;
        float maximum = NODATA;

        if (row0 > row1)
            std::swap(row0, row1);

        if (col0 > col1)
            std::swap(col0, col1);

        row0 = std::max(row0, int(0));
        col0 = std::max(col0, int(0));
        row1 = std::min(row1, myGrid->header.nrRows-1);
        col1 = std::min(col1, myGrid->header.nrCols-1);

        bool isFirstValue = true;
        for (int row = row0; row <= row1; row++)
        {
            for (int col = col0; col <= col1; col++)
            {
                const float myValue = myGrid->value[row][col];
                if (! isEqual(myValue, myGrid->header.flag) && ! isEqual(myValue, NODATA))
                {
                    if (isFirstValue)
                    {
                        minimum = myValue;
                        maximum = myValue;
                        isFirstValue = false;
                    }
                    else
                    {
                        if (myValue < minimum)
                            minimum = myValue;
                        else if (myValue > maximum)
                            maximum = myValue;
                    }
                }
            }
        }

        //  no values
        if (isFirstValue)
        {
            myGrid->colorScale.setRange(NODATA, NODATA);
            return false;
        }

        myGrid->colorScale.setRange(minimum, maximum);

        return true;
    }


    double computeDistancePoint(Crit3DUtmPoint* p0, Crit3DUtmPoint *p1)
    {
        const double dx = p1->x - p0->x;
        const double dy = p1->y - p0->y;

        return sqrt(dx * dx + dy * dy);
    }


    // integer
    float computeDistance(int x1, int y1, int x2, int y2)
    {
        const double dx = static_cast<double>(x2) - static_cast<double>(x1);
        const double dy = static_cast<double>(y2) - static_cast<double>(y1);

        return static_cast<float>(std::sqrt(dx * dx + dy * dy));
    }

    float computeDistance(float x1, float y1, float x2, float y2)
    {
        const float dx = x2 - x1;
        const float dy = y2 - y1;

        return sqrtf(dx * dx + dy * dy);
    }

    double computeDistance(double x1, double y1, double x2, double y2)
    {
        const double dx = x2 - x1;
        const double dy = y2 - y1;

        return sqrt(dx * dx + dy * dy);
    }


    std::vector<float> computeEuclideanDistanceStation2Area(const std::vector<std::vector<int> > &cells,
                                                            const std::vector<std::vector<int> > &stations)
    {
        // è possibile sapere in quale cella (row,col) si trova la stazione?
        const int nrStations = (int)stations.size();
        std::vector<float> distanceList(nrStations, NODATA);

        if (cells.empty())
            return distanceList;

        for (int i=0; i < nrStations; i++)
        {
            float minDistance = std::numeric_limits<float>::max();

            for (int j=0; j < (int)cells.size(); ++j)
            {
                const float dx = float(stations[i][0] - cells[j][0]);
                const float dy = float(stations[i][1] - cells[j][1]);
                minDistance = std::min(minDistance, dx*dx + dy*dy);
            }

            distanceList[i] = float(sqrt(minDistance));
        }

        return distanceList;
    }


    std::vector<int> computeManhattanDistanceStation2Area(const std::vector<std::vector<int> > &cells,
                                                           const std::vector<std::vector<int> > &stations)
    {
        // è possibile sapere in quale cella (row,col) si trova la stazione?
        const int nrStations = (int)stations.size();
        std::vector<int> distanceList(nrStations, NODATA);

        if (cells.empty())
            return distanceList;

        for (int i=0; i < nrStations; i++)
        {
            distanceList[i] = abs(stations[i][0] - cells[0][0]) + abs(stations[i][1] - cells[0][1]);
            for (int j=1; j < (int)cells.size(); j++)
            {
                distanceList[i] = std::min(distanceList[i], abs(stations[i][0] - cells[j][0]) + abs(stations[i][1] - cells[j][1]));
            }
        }

        return distanceList;
    }


    void getRowColFromXY(const Crit3DRasterHeader& myHeader, double x, double y, int *row, int *col)
    {
        *row = (myHeader.nrRows - 1) - int(floor((y - myHeader.llCorner.y) * myHeader.invCellSize));
        *col = int(floor((x - myHeader.llCorner.x) * myHeader.invCellSize));
    }

    void getRowColFromXY(const Crit3DRasterHeader& myHeader, double x, double y, int& row, int& col)
    {
        row = (myHeader.nrRows - 1) - int(floor((y - myHeader.llCorner.y) * myHeader.invCellSize));
        col = int(floor((x - myHeader.llCorner.x) * myHeader.invCellSize));
    }

    void getRowColFromXY(const Crit3DRasterHeader& myHeader, const Crit3DUtmPoint& p, int *row, int *col)
    {
        *row = (myHeader.nrRows - 1) - int(floor((p.y - myHeader.llCorner.y) * myHeader.invCellSize));
        *col = int(floor((p.x - myHeader.llCorner.x) * myHeader.invCellSize));
    }

    void getRowColFromXY(const Crit3DRasterHeader& myHeader, const Crit3DUtmPoint& p, Crit3DRasterCell* v)
    {
        v->row = (myHeader.nrRows - 1) - int(floor((p.y - myHeader.llCorner.y) * myHeader.invCellSize));
        v->col = int(floor((p.x - myHeader.llCorner.x) * myHeader.invCellSize));
    }

    void getRowColFromLonLat_zeroSouth(const Crit3DLatLonHeader& myHeader, double lon, double lat, int *row, int *col)
    {
        *row = int(floor((lat - myHeader.llCorner.latitude) / myHeader.dy));
        *col = int(floor((lon - myHeader.llCorner.longitude) / myHeader.dx));
    }

    void getRowColFromLatLon(const Crit3DLatLonHeader& latLonHeader, const Crit3DGeoPoint& p, int* row, int* col)
    {
        *row = (latLonHeader.nrRows - 1) - int(floor((p.latitude - latLonHeader.llCorner.latitude) / latLonHeader.dy));
        *col = int(floor((p.longitude - latLonHeader.llCorner.longitude) / latLonHeader.dx));
    }

    bool isOutOfGridRowCol(int row, int col, const Crit3DRasterGrid& myGrid)
    {
        // it works because if row is < 0 it becomes a huge unsigned → out of range
        return (unsigned(row) >= unsigned(myGrid.header.nrRows) ||
                unsigned(col) >= unsigned(myGrid.header.nrCols) );
    }

    bool isOutOfGridRowCol(int row, int col, const Crit3DRasterHeader& header)
    {
        // it works because if row is < 0 it becomes a huge unsigned → out of range
        return ( unsigned(row) >= unsigned(header.nrRows) ||
                 unsigned(col) >= unsigned(header.nrCols) );
    }

    bool isOutOfGridRowCol(int row, int col, const Crit3DLatLonHeader& header)
    {
        // it works because if row is < 0 it becomes a huge unsigned → out of range
        return ( unsigned(row) >= unsigned(header.nrRows) ||
                 unsigned(col) >= unsigned(header.nrCols) );
    }

    void getUtmXYFromRowColSinglePrecision(const Crit3DRasterGrid& myGrid,
                                            int row, int col, float* myX, float* myY)
    {
        *myX = float(myGrid.header.llCorner.x + myGrid.header.cellSize * (col + 0.5));
        *myY = float(myGrid.header.llCorner.y + myGrid.header.cellSize * (myGrid.header.nrRows - row - 0.5));
    }

    void getUtmXYFromRowColSinglePrecision(const Crit3DRasterHeader& myHeader,
                                           int row, int col, float* myX, float* myY)
    {
        *myX = float(myHeader.llCorner.x + myHeader.cellSize * (col + 0.5));
        *myY = float(myHeader.llCorner.y + myHeader.cellSize * (myHeader.nrRows - row - 0.5));
    }

    void getUtmXYFromRowCol(const Crit3DRasterHeader& myHeader, int row, int col, double* myX, double* myY)
    {
            *myX = myHeader.llCorner.x + myHeader.cellSize * (col + 0.5);
            *myY = myHeader.llCorner.y + myHeader.cellSize * (myHeader.nrRows - row - 0.5);
    }

    void getUtmXYFromRowCol(Crit3DRasterHeader *myHeader, int row, int col, double* myX, double* myY)
    {
        *myX = myHeader->llCorner.x + myHeader->cellSize * (col + 0.5);
        *myY = myHeader->llCorner.y + myHeader->cellSize * (myHeader->nrRows - row - 0.5);
    }

    void getLatLonFromRowCol(const Crit3DLatLonHeader& latLonHeader, int row, int col, double* lat, double* lon)
    {
            *lon = latLonHeader.llCorner.longitude + latLonHeader.dx * (col + 0.5);
            *lat = latLonHeader.llCorner.latitude + latLonHeader.dy * (latLonHeader.nrRows - row - 0.5);
    }

    void getLatLonFromRowCol(const Crit3DLatLonHeader& latLonHeader, const Crit3DRasterCell& v, Crit3DGeoPoint* p)
    {
            p->longitude = latLonHeader.llCorner.longitude + latLonHeader.dx * (v.col + 0.5);
            p->latitude = latLonHeader.llCorner.latitude + latLonHeader.dy * (latLonHeader.nrRows - v.row - 0.5);
    }

    float getValueFromUTMPoint(const Crit3DRasterGrid& myGrid, const Crit3DUtmPoint& utmPoint)
    {
        return myGrid.getValueFromXY(utmPoint.x, utmPoint.y);
    }

    float getValueFromXY(const Crit3DRasterGrid& myGrid, double x, double y)
    {
        return myGrid.getValueFromXY(x, y);
    }

    bool isOutOfGridXY(double x, double y, const Crit3DRasterHeader& header)
    {
        return ((x < header.llCorner.x) || (y < header.llCorner.y) ||
                (x >= (header.llCorner.x + header.nrCols * header.cellSize)) ||
                (y >= (header.llCorner.y + header.nrRows * header.cellSize)));
    }

    void getLatLonFromUtm(const Crit3DGisSettings& gisSettings, double utmX, double utmY, double *myLat, double *myLon)
    {
        gis::utmToLatLon(gisSettings.utmZone, gisSettings.startLocation.latitude, utmX, utmY, myLat, myLon);
    }

    void getLatLonFromUtm(const Crit3DGisSettings& gisSettings, const Crit3DUtmPoint& utmPoint, Crit3DGeoPoint& geoPoint)
    {
        gis::utmToLatLon(gisSettings.utmZone, gisSettings.startLocation.latitude, utmPoint.x, utmPoint.y, &(geoPoint.latitude), &(geoPoint.longitude));
    }


    /*!
     * \brief Converts lat/int to UTM coords.  Equations from USGS Bulletin 1532.
     * Source:
     *      Defense Mapping Agency. 1987b. DMA Technical Report:
     *      Supplement to Department of Defense World Geodetic System.
     *      1984 Technical Report. Part I and II. Washington, DC: Defense Mapping Agency
     * \param lat in decimal degrees
     * \param lon in decimal degrees
     * \param utmEasting: East Longitudes are positive, West longitudes are negative.
     * \param utmNorthing: North latitudes are positive, South latitudes are negative.
     * \param zoneNumber
     */
    void latLonToUtm(double lat, double lon, double *utmEasting, double *utmNorthing, int *zoneNumber)
    {
        //!< Make sure the longitude is between -180.00 .. 179.9: */
        const double lonTemp = (lon + 180.) - floor((lon + 180.) / 360.) * 360. - 180.;

        *zoneNumber = int(floor((lonTemp + 180.) / 6.)) + 1;

        //!<  Special zones for Norway: */
        if ((lat >= 56.0) && (lat < 64.0) && (lonTemp >= 3.0) && (lonTemp < 12.0))
            (*zoneNumber) = 32 ;

        //!<  Special zones for Svalbard: */
        if ((lat >= 72.0)&&(lat < 84.0))
        {
            if ((lonTemp >= 0) && (lonTemp < 9.0))
                (*zoneNumber) = 31;
            else if ((lonTemp >= 9.0)&& (lonTemp < 21.0))
                (*zoneNumber) = 33;
            else if ((lonTemp >= 21.0)&& ( lonTemp < 33.0))
                (*zoneNumber) = 35;
            else if ((lonTemp >= 33.0)&& (lonTemp < 42.0))
                (*zoneNumber) = 37;
        }

        latLonToUtmForceZone(*zoneNumber, lat, lon, utmEasting, utmNorthing);
    }


    void getUtmFromLatLon(int zoneNumber, const Crit3DGeoPoint& geoPoint, Crit3DUtmPoint* utmPoint)
    {
        latLonToUtmForceZone(zoneNumber, geoPoint.latitude, geoPoint.longitude, &(utmPoint->x), &(utmPoint->y));
    }

    void getUtmFromLatLon(const Crit3DGisSettings& gisSettings, double latitude, double longitude, double *utmX, double *utmY)
    {
        latLonToUtmForceZone(gisSettings.utmZone, latitude, longitude, utmX, utmY);
    }


    /*!
          \brief equivalent to latLonToUtm forcing UTM zone.
    */
    void latLonToUtmForceZone(int zoneNumber, double lat, double lon, double *utmEasting, double *utmNorthing)
    {
        constexpr double ellipsoidK0 = 0.9996;

        Crit3DEllipsoid referenceEllipsoid;
        const double ae = referenceEllipsoid.equatorialRadius;
        const double eccSquared = referenceEllipsoid.eccentricitySquared;

        //!<  make sure the longitude is between -180.00 .. 179.9: */
        const double lonTemp = (lon + 180.) - floor((lon + 180.) / 360.) * 360. - 180.;

        const double latRad = lat * DEG_TO_RAD;
        const double lonRad = lonTemp * DEG_TO_RAD;

        //!<  puts origin in middle of zone */
        const double lonOrigin = (zoneNumber - 1.) * 6. - 180. + 3.;
        const double lonOriginRad = lonOrigin * DEG_TO_RAD;

        const double eccPrimeSquared = eccSquared / (1. - eccSquared);

        const double n = ae / sqrt(1. - eccSquared * sin(latRad) * sin(latRad));
        const double t = tan(latRad) * tan(latRad);
        const double c = eccPrimeSquared * cos(latRad) * cos(latRad);
        const double a = cos(latRad) * (lonRad - lonOriginRad);

        const double m = ae * ((1 - eccSquared / 4 - 3 * eccSquared * eccSquared / 64
          - 5 * eccSquared * eccSquared * eccSquared / 256) * latRad
          - (3 * eccSquared / 8 + 3 * eccSquared * eccSquared / 32
          + 45 * eccSquared * eccSquared * eccSquared / 1024) * sin(2 * latRad)
          + (15 * eccSquared * eccSquared / 256
          + 45 * eccSquared * eccSquared * eccSquared / 1024) * sin(4 * latRad)
          - (35 * eccSquared * eccSquared * eccSquared / 3072) * sin(6 * latRad));

        *utmEasting = (ellipsoidK0 * n * (a + (1 - t + c) * a * a * a / 6
                   + (5 - 18 * t + t * t + 72 * c
                   - 58 * eccPrimeSquared) * a * a * a * a * a / 120)
                   + 500000.0);

        *utmNorthing = (ellipsoidK0 * (m + n * tan(latRad) * (a * a / 2
                    + (5 - t + 9 * c + 4 * c * c) * a * a * a * a / 24
                    + (61 - 58 * t + t * t + 600 * c
                    - 330 * eccPrimeSquared) * a * a * a * a * a * a / 720)));

        //!<  offset for southern hemisphere: */
        if (lat < 0)
            (*utmNorthing) += 10000000.;

    }

    /*!
     * \brief Converts UTM coords to Lat/Lng.  Equations from USGS Bulletin 1532.
     * \param zoneNumber
     * \param referenceLat: [degree] offset used for southern hemisphere
     * \param utmEasting:   [m] East Longitudes are positive, West longitudes are negative.
     * \param utmNorthing:  [m] North latitudes are positive, South latitudes are negative.
     * \param lat in decimal degrees.
     * \param lon in decimal degrees.
     */
    void utmToLatLon(int zoneNumber, double referenceLat, double utmEasting, double utmNorthing, double *lat, double *lon)
    {
        constexpr double ellipsoidK0 = 0.9996;

        //double ae, e1, eccSquared, eccPrimeSquared, n1, t1, c1, r1, d, m, x, y;
        //double longOrigin , mu , phi1Rad;

        Crit3DEllipsoid referenceEllipsoid;
        const double ae = referenceEllipsoid.equatorialRadius;
        const double eccSquared = referenceEllipsoid.eccentricitySquared;

        const double e1 = (1. - sqrt(1. - eccSquared)) / (1. + sqrt(1. - eccSquared));

        /*! offset for longitude */
        const double x = utmEasting - 500000.0;
        double y = utmNorthing;

        /*! offset used for southern hemisphere */
        if (referenceLat < 0)
            y -= 10000000.;

        const double eccPrimeSquared = (eccSquared) / (1. - eccSquared);

        const double m = y / ellipsoidK0;
        const double mu = m / (ae * (1. - eccSquared / 4. - 3. * eccSquared * eccSquared / 64.
           - 5. * eccSquared * eccSquared * eccSquared / 256.));

        const double phi1Rad = mu + (3.0 * e1 / 2.0 - 27.0 * e1 * e1 * e1 / 32.0) * sin(2.0 * mu)
                + (21.0 * e1 * e1 / 16.0 - 55.0 * e1 * e1 * e1 * e1 / 32.0) * sin(4.0 * mu)
                + (151.0 * e1 * e1 * e1 / 96.0) * sin(6.0 * mu);

        const double n1 = ae / sqrt(1.0 - eccSquared * sin(phi1Rad) * sin(phi1Rad));
        const double t1 = tan(phi1Rad) * tan(phi1Rad);
        const double c1 = eccPrimeSquared * cos(phi1Rad) * cos(phi1Rad);
        const double r1 = ae * (1.0 - eccSquared) / pow(1.0 - eccSquared
                            * (sin(phi1Rad) * sin(phi1Rad)),1.5);
        const double d = x / (n1 * ellipsoidK0);

        *lat = phi1Rad - (n1 * tan(phi1Rad) / r1) * (d * d / 2.0
            - (5.0 + 3.0 * t1 + 10 * c1 - 4.0 * c1 * c1
            - 9.0 * eccPrimeSquared) * d * d * d * d / 24.0
            + (61.0 + 90.0 * t1 + 298 * c1 + 45.0 * t1 * t1
            - 252.0 * eccPrimeSquared - 3.0 * c1 * c1) * d * d * d * d * d * d / 720.0);

        *lat *= RAD_TO_DEG;

        *lon = (d - (1.0 + 2.0 * t1 + c1) * d * d * d / 6.0
            + (5.0 - 2.0 * c1 + 28 * t1 - 3.0 * c1 * c1
            + 8.0 * eccPrimeSquared + 24.0 * t1 * t1)
            * d * d * d * d * d / 120.0) / cos(phi1Rad);

        /*! puts origin in middle of zone */
        const double longOrigin = double(zoneNumber - 1.) * 6. - 180. + 3.;

        *lon *= RAD_TO_DEG ;
        *lon += longOrigin ;
    }


    /*!
    * UTM zone:   [1,60]
    * Time zone:  [-12,12]
    * lon:        [-180,180]
    */
    bool isValidUtmTimeZone(int utmZone, int timeZone)
    {
        const double lonUtmZone = (double(utmZone) - 1.) * 6. - 180. + 3.;
        const double lonTimeZone = double(timeZone) * 15.;

        if (fabs(lonTimeZone - lonUtmZone) <= 7.5f)
            return true;
        else
            return false;
    }


    bool computeLatLonMaps(const gis::Crit3DRasterGrid& myGrid,
                           gis::Crit3DRasterGrid* latMap, gis::Crit3DRasterGrid* lonMap,
                           const gis::Crit3DGisSettings& gisSettings)
    {
        if (! myGrid.isLoaded)
            return false;

        double latDegrees, lonDegrees;
        double utmX, utmY;

        if (! latMap->initializeGrid(myGrid) || ! lonMap->initializeGrid(myGrid))
            return false;

        const int nrRows = myGrid.header.nrRows;
        const int nrCols = myGrid.header.nrCols;
        const float flag = myGrid.header.flag;

        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (! isEqual(myGrid.value[row][col], flag))
                {
                    myGrid.getXY(row, col, utmX, utmY);
                    getLatLonFromUtm(gisSettings, utmX, utmY, &latDegrees, &lonDegrees);

                    latMap->value[row][col] = float(latDegrees);
                    lonMap->value[row][col] = float(lonDegrees);
                }

        gis::updateMinMaxRasterGrid(latMap);
        gis::updateMinMaxRasterGrid(lonMap);

        return true;
    }


    bool computeSlopeAspectBoundary(const gis::Crit3DRasterGrid& dem, gis::Crit3DRasterGrid* slopeMap,
                                    gis::Crit3DRasterGrid* aspectMap, float z, int row, int col)
    {
        if (!dem.isLoaded || !slopeMap || !aspectMap)
            return false;

        const float flag = dem.header.flag;
        if (isEqual(z, flag) || isEqual(z, NODATA))
            return false;

        const double h = dem.header.cellSize;
        if (h <= 0.0)
            return false;

        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        double sxz = 0.0, syz = 0.0;
        int validNeighbours = 0;

        for (int dr = -1; dr <= 1; ++dr)
        {
            for (int dc = -1; dc <= 1; ++dc)
            {
                if (dr == 0 && dc == 0)
                    continue;

                const float z1 = dem.getValueFromRowCol(row + dr, col + dc);
                if (isEqual(z1, flag) || isEqual(z1, NODATA))
                    continue;

                const double w = (dr == 0 || dc == 0) ? 2.0 : 1.0;  // Pesi di Horn
                const double dx = dc * h;                           // Est positivo
                const double dy = -dr * h;                          // Nord positivo (row cresce verso Sud)
                const double dz = double(z1) - double(z);

                sxx += w * dx * dx;
                syy += w * dy * dy;
                sxy += w * dx * dy;
                sxz += w * dx * dz;
                syz += w * dy * dz;
                ++validNeighbours;
            }
        }

        if (validNeighbours == 0)
        {
            slopeMap->value[row][col] = 0.f;
            aspectMap->value[row][col] = 0.f;
            return true;
        }

        double gx = 0.0;                        // dz/dx (Est)
        double gy = 0.0;                        // dz/dy (Nord)
        const double det = sxx * syy - sxy * sxy;
        const double trace = sxx + syy;

        if (det > 1e-12 * trace * trace)
        {
            gx = (syy * sxz - sxy * syz) / det;
            gy = (sxx * syz - sxy * sxz) / det;
        }
        else if (trace > 0.0)
        {
            // Vicini tutti collineari col centro (es. punta di cresta di una sola cella)
            gx = sxz / trace;
            gy = syz / trace;
        }

        if (std::fabs(gx) < EPSILON && std::fabs(gy) < EPSILON)
        {
            slopeMap->value[row][col] = 0.f;
            aspectMap->value[row][col] = 0.f;
            return true;
        }

        const double slopeDeg = std::atan(std::sqrt(gx * gx + gy * gy)) * RAD_TO_DEG;
        slopeMap->value[row][col] = static_cast<float>(slopeDeg);

        // Azimut di massima pendenza discendente (-gx, -gy): 0° = Nord, senso orario
        double aspectDeg = std::atan2(-gx, -gy) * RAD_TO_DEG;
        if (aspectDeg < 0.0)
            aspectDeg += 360.0;

        aspectMap->value[row][col] = static_cast<float>(aspectDeg);
        return true;
    }


    // Horn (3x3 standard)
    bool computeSlopeAspectMaps(const gis::Crit3DRasterGrid& dem,
                                gis::Crit3DRasterGrid* slopeMap,
                                gis::Crit3DRasterGrid* aspectMap)
    {
        if (!dem.isLoaded || !slopeMap || !aspectMap)
            return false;

        const double cellSize = dem.header.cellSize;

        if (! slopeMap->initializeGrid(dem) || ! aspectMap->initializeGrid(dem))
            return false;

        const float flag = dem.header.flag;
        const int nrRows = dem.header.nrRows;
        const int nrCols = dem.header.nrCols;

        for (int row = 0; row < nrRows; ++row)
        {
            for (int col = 0; col < nrCols; ++col)
            {
                const float z = dem.value[row][col];

                if (isEqual(z, flag))
                    continue;

                if (isBoundary(dem, row, col))
                {
                    computeSlopeAspectBoundary(dem, slopeMap, aspectMap, z, row, col);
                    continue;
                }

                const double z1 = dem.value[row-1][col-1];
                const double z2 = dem.value[row-1][col];
                const double z3 = dem.value[row-1][col+1];
                const double z4 = dem.value[row][col-1];

                const double z6 = dem.value[row][col+1];
                const double z7 = dem.value[row+1][col-1];
                const double z8 = dem.value[row+1][col];
                const double z9 = dem.value[row+1][col+1];

                // Horn derivatives
                const double dzdx =
                    ((z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)) / (8.0 * cellSize);

                const double dzdy =
                    ((z7 + 2*z8 + z9) - (z1 + 2*z2 + z3)) / (8.0 * cellSize);

                if (std::fabs(dzdx) < EPSILON && std::fabs(dzdy) < EPSILON)
                {
                    slopeMap->value[row][col] = 0.0;
                    aspectMap->value[row][col] = 0.0;
                    continue;
                }

                // slope
                const double slopeRad = std::atan(std::sqrt(dzdx*dzdx + dzdy*dzdy));

                slopeMap->value[row][col] = float(slopeRad * RAD_TO_DEG);

                // aspect
                double aspect = std::atan2(dzdy, -dzdx);

                // convert to GIS compass (0 = North, clockwise)
                aspect = 90.0 - aspect * RAD_TO_DEG;
                if (aspect < 0)
                    aspect += 360.0;

                aspectMap->value[row][col] = (float)aspect;
            }
        }

        gis::updateMinMaxRasterGrid(slopeMap);
        gis::updateMinMaxRasterGrid(aspectMap);

        return true;
    }


    bool mapAlgebra(gis::Crit3DRasterGrid* map1, gis::Crit3DRasterGrid* map2,
                    gis::Crit3DRasterGrid* outputMap, operationType myOperation)
    {
        if (! map1 || ! map2 || ! outputMap)
            return false;

        if (! map1->isLoaded || ! map2->isLoaded)
            return false;

        // output aliasing an input: initializeGrid would destroy it, so use a temporary raster
        if (outputMap == map1 || outputMap == map2)
        {
            Crit3DRasterGrid tmpGrid;
            if (! mapAlgebra(map1, map2, &tmpGrid, myOperation))
                    return false;

            return outputMap->copyGrid(tmpGrid);
        }

        const bool isSameHeader = compareGrids(*map1, *map2);

        if (! outputMap->initializeGrid(map1->header))
            return false;

        const float flag1 = map1->header.flag;
        const float flag2 = map2->header.flag;

        for (int row=0; row < outputMap->header.nrRows; ++row)
            for (int col=0; col < outputMap->header.nrCols; ++col)
            {
                const float x = map1->value[row][col];
                if (! isEqual(x, flag1))
                {
                    float y;
                    if (isSameHeader)
                    {
                        y = map2->value[row][col];
                    }
                    else
                    {
                        double utmx, utmy;
                        map1->getXY(row, col, utmx, utmy);
                        y = map2->getValueFromXY(utmx, utmy);
                    }

                    if (! isEqual(y, flag2))
                    {
                        if (myOperation == operationMin)
                            outputMap->value[row][col] = std::min(x, y);
                        else if (myOperation == operationMax)
                            outputMap->value[row][col] = std::max(x, y);
                        else if (myOperation == operationSum)
                            outputMap->value[row][col] = (x + y);
                        else if (myOperation == operationSubtract)
                            outputMap->value[row][col] = (x - y);
                        else if (myOperation == operationProduct)
                            outputMap->value[row][col] = (x * y);
                        else if (myOperation == operationDivide)
                        {
                            if (y != 0.f)
                                outputMap->value[row][col] = (x / y);
                        }
                    }
                }
            }

        gis::updateMinMaxRasterGrid(outputMap);
        return true;
    }


    // map1 and outputMap have to be the same header
    bool mapAlgebra(gis::Crit3DRasterGrid* map1, float myValue,
                    gis::Crit3DRasterGrid* outputMap, operationType myOperation)
    {
        if (outputMap == nullptr || map1 == nullptr)
            return false;

        if (! map1->isLoaded || ! outputMap->isLoaded)
            return false;

        if (! compareGrids(*map1, *outputMap))
            return false;

        // check before modifying the output (a failure in the middle would leave it half-written)
        if (myOperation == operationDivide && myValue == 0.f)
            return false;

        const float flag = map1->header.flag;
        const int nrRows = outputMap->header.nrRows;
        const int nrCols = outputMap->header.nrCols;

        for (int row=0; row < nrRows; row++)
        {
            for (int col=0; col < nrCols; col++)
            {
                if (! isEqual(map1->value[row][col], flag))
                {
                    if (myOperation == operationMin)
                        outputMap->value[row][col] = std::min(map1->value[row][col], myValue);
                    else if (myOperation == operationMax)
                        outputMap->value[row][col] = std::max(map1->value[row][col], myValue);
                    else if (myOperation == operationSum)
                        outputMap->value[row][col] = (map1->value[row][col] + myValue);
                    else if (myOperation == operationSubtract)
                        outputMap->value[row][col] = (map1->value[row][col] - myValue);
                    else if (myOperation == operationProduct)
                        outputMap->value[row][col] = (map1->value[row][col] * myValue);
                    else if (myOperation == operationDivide)
                        outputMap->value[row][col] = (map1->value[row][col] / myValue);
                }
                else
                    outputMap->value[row][col] = outputMap->header.flag;
            }
        }

        gis::updateMinMaxRasterGrid(outputMap);
        return true;
    }


    /*!
     * \brief isStrictMaximum
     * \return true if value(row, col) > values of all neighbours
     */
    bool isMaximum(const Crit3DRasterGrid& myGrid, bool isStrictMaximum, int row, int col)
    {
        const float z = myGrid.getValueFromRowCol(row, col);
        if (isEqual(z, myGrid.header.flag))
            return false;

        for (int r = -1; r <= 1; ++r)
        {
            for (int c = -1; c <= 1; ++c)
            {
                if (r != 0 || c != 0)
                {
                    const float neighborZ = myGrid.getValueFromRowCol(row+r, col+c);
                    if (! isEqual(neighborZ, myGrid.header.flag))
                    {
                        if (isStrictMaximum)
                        {
                            if (z <= neighborZ)
                            return false;
                        }
                        else
                        {
                            if (z < neighborZ)
                                return false;
                        }
                    }
                }
            }
        }

        return true;
    }


    /*!
     * \brief return true if value(row, col) <= all values of neighbours
     */
    bool isMinimum(const Crit3DRasterGrid& myGrid, bool isStrictMinumum, int row, int col)
    {
        const float z = myGrid.getValueFromRowCol(row, col);
        if (isEqual(z, myGrid.header.flag))
            return false;

        for (int r=-1; r<=1; ++r)
        {
            for (int c=-1; c<=1; ++c)
            {
                if ((r != 0 || c != 0))
                {
                    const float neighborZ = myGrid.getValueFromRowCol(row+r, col+c);
                    if (! isEqual(neighborZ, myGrid.header.flag))
                    {
                        if (isStrictMinumum)
                        {
                            if (z >= neighborZ)
                                return false;
                        }
                        else
                        {
                            if (z > neighborZ)
                                return false;
                        }
                    }
                }
            }
        }

        return true;
    }


    /*!
     * \brief isMinimumOrNearMinimum
     * \return true if (row, col) is a minimum, or adjacent to a minimum
     */
    bool isMinimumOrNearMinimum(const Crit3DRasterGrid& myGrid, int row, int col)
    {
        const float z = myGrid.getValueFromRowCol(row, col);
        if (! isEqual(z, myGrid.header.flag))
        {
            for (int r=-1; r <= 1; r++)
            {
                for (int c=-1; c <= 1; c++)
                {
                    if (isMinimum(myGrid, false, row + r, col + c))
                        return true;
                }
            }
        }

        return false;
    }


    bool isBoundaryRunoff(const Crit3DIndexGrid& indexMap, const Crit3DRasterGrid& dtm,
                          const Crit3DRasterGrid& aspectMap, const Crit3DRasterGrid& slopeMap, int row, int col)
    {
        // not boundary -> skip
        if (! isBoundary(dtm, row, col))
            return false;

        // check index map
        const long index = indexMap.getValueFromRowCol(row, col);
        const long flagIndex = long(indexMap.header.flag);
        if (index == flagIndex)
            return false;

        // strict minimum -> is boundary runoff
        if (isMinimum(dtm, true, row, col))
            return true;

        // check slope
        const float slope = slopeMap.getValueFromRowCol(row, col);
        if (isEqual(slope, slopeMap.header.flag) || isEqual(slope, NODATA))
            return false;

        if (isEqual(slope, 0.f))
        {
            // local minimum -> boundary runoff
            return isMinimum(dtm, false, row, col);
        }

        // check aspect
        float aspect = aspectMap.getValueFromRowCol(row, col);
        if (isEqual(aspect, aspectMap.header.flag) || isEqual(aspect, NODATA))
            return false;

        // Normalizzazione dell'angolo nell'intervallo [0, 360)
        while (aspect < 0.0f)
            aspect += 360.0f;
        while (aspect >= 360.0f)
            aspect -= 360.0f;

        // Partizione D8: ciascuno degli 8 ottanti copre un arco di 45°
        // Offset di 22.5° per centrare l'ottante 0 sul Nord (337.5° - 22.5°)
        const int octant = static_cast<int>(std::floor((aspect + 22.5f) / 45.0f)) % 8;

        // Tabella delle direzioni D8:
        // 0: N, 1: NE, 2: E, 3: SE, 4: S, 5: SW, 6: W, 7: NW
        static const int dr[8] = {-1, -1,  0,  1,  1,  1,  0, -1};
        static const int dc[8] = { 0,  1,  1,  1,  0, -1, -1, -1};

        const int r = dr[octant];
        const int c = dc[octant];

        long indexBoundary = indexMap.getValueFromRowCol(row + r, col + c);

        return (indexBoundary == flagIndex);
    }


    /*!
     * \brief return true if one neighbour (at least) is nodata
     */
    bool isBoundary(const Crit3DRasterGrid& myGrid, int row, int col)
    {
        const float z = myGrid.getValueFromRowCol(row, col);
        const float flag = myGrid.header.flag;

        if (isEqual(z, flag))
            return false;

        for (int r = -1; r <= 1; ++r)
        {
            for (int c = -1; c <= 1; ++c)
            {
                if (r != 0 || c != 0)
                {
                    const float zBoundary = myGrid.getValueFromRowCol(row + r, col + c);
                    if (isEqual(zBoundary, flag))
                        return true;
                }
            }
        }

        return false;
    }


    float prevailingValue(const std::vector<float>& valueList)
    {
        if (valueList.empty())
            return NODATA;

        std::vector <float> values;
        std::vector <unsigned int> counters;

        values.push_back(valueList[0]);
        counters.push_back(1);
        for (size_t i = 1; i < valueList.size(); ++i)
        {
            bool isFound = false;
            size_t j = 0;
            while ((j < values.size()) && (! isFound))
            {
                if (isEqual(valueList[i], values[j]))
                {
                    isFound = true;
                    counters[j]++;
                }
                j++;
            }

            if (! isFound)
            {
                values.push_back(valueList[i]);
                counters.push_back(1);
            }
        }

        unsigned int maxCount = counters[0];
        float prevailing = values[0];
        for (size_t i = 1; i < values.size(); i++)
        {
            if (counters[i] > maxCount)
            {
                maxCount = counters[i];
                prevailing = values[i];
            }
        }

        return prevailing;
    }


    bool prevailingMap(const Crit3DRasterGrid& inputMap,  Crit3DRasterGrid *outputMap)
    {
        if (outputMap == nullptr || outputMap == &inputMap
            || ! outputMap->isLoaded || ! inputMap.isLoaded)
            return false;

        double x, y;

        const int dim = 3;
        const double step = outputMap->header.cellSize / (2*dim+1);
        std::vector <float> valuesList;

        for (int row = 0; row < outputMap->header.nrRows ; row++)
            for (int col = 0; col < outputMap->header.nrCols; col++)
            {
                /*! center */
                outputMap->getXY(row, col, x, y);
                valuesList.resize(0);

                for (int i = -dim; i <= dim; i++)
                    for (int j = -dim; j <= dim; j++)
                    {
                        const float value = inputMap.getValueFromXY(x+(i*step), y+(j*step));
                        if (! isEqual(value, inputMap.header.flag))
                            valuesList.push_back(value);
                    }

                if (valuesList.empty())
                    outputMap->value[row][col] = outputMap->header.flag;
                else
                    outputMap->value[row][col] = prevailingValue(valuesList);
            }

        gis::updateMinMaxRasterGrid(outputMap);
        return true;
    }


    float topographicDistance(double x1, double y1, float z1, double x2, double y2, float z2, double distance,
                              const gis::Crit3DRasterGrid& dem)
    {
        if (distance < dem.header.cellSize)
            return 0;

        const int nrStep = int(distance / dem.header.cellSize);

        double Xi, Yi, Xf, Yf;
        float Zi;
        if (z1 < z2)
        {
            Xi = x1;
            Yi = y1;
            Zi = z1;
            Xf = x2;
            Yf = y2;
        }
        else
        {
            Xi = x2;
            Yi = y2;
            Zi = z2;
            Xf = x1;
            Yf = y1;
        }

        const double dx = (Xf - Xi) / double(nrStep);
        const double dy = (Yf - Yi) / double(nrStep);
        float maxDeltaZ = 0;

        for (int i=1; i <= nrStep; ++i)
        {
            double x = Xi + dx*i;
            double y = Yi + dy*i;

            const float demValue = dem.getValueFromXY(x, y);

            if (! isEqual(demValue, dem.header.flag))
                if (demValue > Zi)
                    maxDeltaZ = std::max(maxDeltaZ, demValue - Zi);
        }

        return maxDeltaZ;
    }


    bool computeTopographicDistanceMap(const Crit3DPoint& myPoint, const gis::Crit3DRasterGrid& dem,
                                       Crit3DRasterGrid* myMap)
    {
        if (myMap == nullptr || myMap == &dem || ! dem.isLoaded)
            return false;

        if (! myMap->initializeGrid(dem))
            return false;

        double gridX, gridY;

        for (int row = 0; row < dem.header.nrRows; ++row)
            for (int col = 0; col < dem.header.nrCols; ++col)
            {
                const float demValue = dem.value[row][col];
                if (! isEqual(demValue, dem.header.flag))
                {
                    dem.getXY(row, col, gridX, gridY);

                    const double distance = computeDistance(gridX, gridY, myPoint.utm.x, myPoint.utm.y);

                    myMap->value[row][col] = topographicDistance(gridX, gridY, demValue,
                                            myPoint.utm.x, myPoint.utm.y, (float)myPoint.z, distance, dem);
                }
                else
                    myMap->value[row][col] = myMap->header.flag;
            }

        gis::updateMinMaxRasterGrid(myMap);
        return true;
    }


    /*!
     * \brief computeTopographicDistanceMap_new
     * for each cell: maximum elevation along the line to myPoint, above the lower of the two endpoints.
     * O(N): cells are processed in square rings of increasing Chebyshev distance from myPoint;
     * the maximum along the ray is interpolated from the two cells of the previous ring
     * crossed by the line towards myPoint (XDraw scheme), plus the cell itself.
     */
    bool computeTopographicDistanceMap_new(const Crit3DPoint& myPoint,
                                           const Crit3DRasterGrid& dem, Crit3DRasterGrid* myMap)
    {
        if (myMap == nullptr || myMap == &dem || !dem.isLoaded || dem.value == nullptr)
            return false;

        if (dem.header.cellSize <= 0.0 ||
            isEqual(myPoint.utm.x, NODATA) || isEqual(myPoint.utm.y, NODATA) || isEqual(myPoint.z, NODATA))
            return false;

        if (!myMap->initializeGrid(dem))
            return false;

        const int nrRows = dem.header.nrRows;
        const int nrCols = dem.header.nrCols;
        const float flag = dem.header.flag;
        const double cellSize = dem.header.cellSize;
        const double cellSize2 = cellSize * cellSize;
        const float zPoint = static_cast<float>(myPoint.z);
        constexpr float NO_VALUE = -std::numeric_limits<float>::max();

        int rowP, colP;
        dem.getRowCol(myPoint.utm.x, myPoint.utm.y, rowP, colP);

        // DEM at the point position (last sample of the path when the cell is the lower endpoint)
        float demPoint = dem.getValueFromXY(myPoint.utm.x, myPoint.utm.y);
        if (isEqual(demPoint, flag) || isEqual(demPoint, NODATA))
            demPoint = NO_VALUE;

        // pathMax: max DEM along the path from myPoint (excluded) to the cell (included)
        std::vector<float> pathMax(static_cast<size_t>(nrRows) * static_cast<size_t>(nrCols), NO_VALUE);

        auto index = [nrCols](int row, int col)
        {
            return static_cast<size_t>(row) * static_cast<size_t>(nrCols) + static_cast<size_t>(col);
        };

        auto readPathMax = [&](int r, int c) -> float
        {
            return dem.isOutOfGrid(r, c) ? NO_VALUE : pathMax[index(r, c)];
        };

        auto processCell = [&](int row, int col, int ring)
        {
            float parentMax = NO_VALUE;
            if (ring > 1)
            {
                const int dr = row - rowP;
                const int dc = col - colP;
                const int absDr = std::abs(dr);
                const int absDc = std::abs(dc);
                const double ratio = static_cast<double>(ring - 1) / static_cast<double>(ring);

                if (absDr == ring && absDc == ring)
                {
                    // Ring corner: exact diagonal parent on (ring - 1)
                    const int rp = row - (dr > 0 ? 1 : -1);
                    const int cp = col - (dc > 0 ? 1 : -1);
                    parentMax = readPathMax(rp, cp);
                }
                else if (absDr == ring)
                {
                    // Top/bottom side: exact integer parent row on (ring - 1), interpolate column only
                    const int rp = row - (dr > 0 ? 1 : -1);
                    const double parentCol = colP + dc * ratio;
                    const int c0 = static_cast<int>(std::floor(parentCol));
                    const int c1 = static_cast<int>(std::ceil(parentCol));
                    const double w = parentCol - c0;

                    const float m0 = readPathMax(rp, c0);
                    const float m1 = (c1 == c0) ? m0 : readPathMax(rp, c1);

                    if (m0 == NO_VALUE) parentMax = m1;
                    else if (m1 == NO_VALUE) parentMax = m0;
                    else parentMax = static_cast<float>(m0 * (1.0 - w) + m1 * w);
                }
                else
                {
                    // Left/right side: exact integer parent col on (ring - 1), interpolate row only
                    const int cp = col - (dc > 0 ? 1 : -1);
                    const double parentRow = rowP + dr * ratio;
                    const int r0 = static_cast<int>(std::floor(parentRow));
                    const int r1 = static_cast<int>(std::ceil(parentRow));
                    const double w = parentRow - r0;

                    const float m0 = readPathMax(r0, cp);
                    const float m1 = (r1 == r0) ? m0 : readPathMax(r1, cp);

                    if (m0 == NO_VALUE) parentMax = m1;
                    else if (m1 == NO_VALUE) parentMax = m0;
                    else parentMax = static_cast<float>(m0 * (1.0 - w) + m1 * w);
                }
            }

            const float z = dem.value[row][col];
            const bool isValid = !isEqual(z, flag) && !isEqual(z, NODATA);
            pathMax[index(row, col)] = isValid ? std::max(parentMax, z) : parentMax;

            if (!isValid)
                return;

            double x, y;
            dem.getXY(row, col, x, y);
            const double dx = x - myPoint.utm.x;
            const double dy = y - myPoint.utm.y;
            if (dx * dx + dy * dy < cellSize2)
            {
                myMap->value[row][col] = 0.f;
                return;
            }

            float maxDeltaZ = 0.f;
            if (z < zPoint)
            {
                const float maxAlong = std::max(parentMax, demPoint);
                if (maxAlong != NO_VALUE)
                    maxDeltaZ = maxAlong - z;
            }
            else
            {
                maxDeltaZ = pathMax[index(row, col)] - zPoint;
            }

            myMap->value[row][col] = std::max(0.f, maxDeltaZ);
        };

        // Rings that intersect the grid (myPoint may be outside)
        const int minRing = std::max({0, -rowP, rowP - (nrRows - 1), -colP, colP - (nrCols - 1)});
        const int maxRing = std::max({std::abs(rowP), std::abs(rowP - (nrRows - 1)),
                                      std::abs(colP), std::abs(colP - (nrCols - 1))});

        for (int ring = minRing; ring <= maxRing; ++ring)
        {
            const int col0 = std::max(colP - ring, 0);
            const int col1 = std::min(colP + ring, nrCols - 1);

            // Top side (includes top corners)
            const int topRow = rowP - ring;
            if (topRow >= 0 && topRow < nrRows)
            {
                for (int col = col0; col <= col1; ++col)
                    processCell(topRow, col, ring);
            }

            // Bottom side (includes bottom corners)
            const int botRow = rowP + ring;
            if (ring > 0 && botRow >= 0 && botRow < nrRows)
            {
                for (int col = col0; col <= col1; ++col)
                    processCell(botRow, col, ring);
            }

            // Left and right sides (excluding corners)
            const int leftCol = colP - ring;
            const int rightCol = colP + ring;
            const bool hasLeft = (leftCol >= 0 && leftCol < nrCols);
            const bool hasRight = (ring > 0 && rightCol >= 0 && rightCol < nrCols);

            if (hasLeft || hasRight)
            {
                const int row0 = std::max(rowP - ring + 1, 0);
                const int row1 = std::min(rowP + ring - 1, nrRows - 1);
                for (int row = row0; row <= row1; ++row)
                {
                    if (hasLeft)  processCell(row, leftCol, ring);
                    if (hasRight) processCell(row, rightCol, ring);
                }
            }
        }

        updateMinMaxRasterGrid(myMap);
        return true;
    }


    double closestDistanceFromGrid(const Crit3DPoint &myPoint, const gis::Crit3DRasterGrid& dem)
    {
        float demValue = gis::getValueFromXY(dem, myPoint.utm.x, myPoint.utm.y);
        if (! isEqual(demValue, dem.header.flag))
        {
            return 0.0;
        }

        double closestDistanceFromGrid = NODATA;
        for (int row = 0; row < dem.header.nrRows; ++row)
        {
            for (int col = 0; col < dem.header.nrCols; ++col)
            {
                if (! isEqual(dem.getValueFromRowCol(row,col), dem.header.flag))
                {
                    double gridX, gridY;
                    dem.getXY(row, col, gridX, gridY);

                    const double distance = computeDistance(gridX, gridY, myPoint.utm.x, myPoint.utm.y);
                    if (isEqual(closestDistanceFromGrid, NODATA) || distance < closestDistanceFromGrid)
                    {
                        closestDistanceFromGrid = distance;
                    }
                }
            }
        }

        return closestDistanceFromGrid;
    }


    bool compareGrids(const gis::Crit3DRasterGrid& first, const gis::Crit3DRasterGrid& second)
    {
        return (first.header.nrRows == second.header.nrRows &&
                first.header.nrCols == second.header.nrCols &&
                isEqual(first.header.cellSize, second.header.cellSize) &&
                isEqual(first.header.llCorner.x, second.header.llCorner.x) &&
                isEqual(first.header.llCorner.y, second.header.llCorner.y));
    }


    /*!
     * \brief resampleGrid
     * \param threshold: minimum ratio of valid values (in the aggregation window)
     * required to compute the new value
     */
    bool resampleGrid(const gis::Crit3DRasterGrid& oldGrid, gis::Crit3DRasterGrid* newGrid,
                      const gis::Crit3DRasterHeader& newHeader, aggregationMethod elab,
                      float threshold)
    {
        if (newGrid == nullptr || newGrid == &oldGrid || !oldGrid.isLoaded)
            return false;

        if (newHeader.cellSize <= 0.0 || oldGrid.header.cellSize <= 0.0)
            return false;

        const double resampleFactor = newHeader.cellSize / oldGrid.header.cellSize;
        if (resampleFactor > 1.0 && elab != aggrCenter && elab != aggrAverage
            && elab != aggrMedian && elab != aggrPrevailing)
            return false;

        if (!newGrid->initializeGrid(newHeader))
            return false;

        newGrid->header.invCellSize = 1.0 / newGrid->header.cellSize;

        const int nrRows = newGrid->header.nrRows;
        const int nrCols = newGrid->header.nrCols;
        const float newFlag = newGrid->header.flag;
        const float oldFlag = oldGrid.header.flag;

        // Passo pari >= 2*ceil(resampleFactor): evita di cadere sui bordi esatti nelle aggregazioni 2x2
        const int baseSteps = std::max(1, static_cast<int>(std::ceil(resampleFactor - 1e-6)));
        const int nrStep = baseSteps * 2;
        const double step = newGrid->header.cellSize / nrStep;
        const double halfOffset = -0.5 * newGrid->header.cellSize + 0.5 * step;

        std::vector<float> values;
        if (resampleFactor > 1.0 && elab != aggrCenter)
            values.reserve(static_cast<size_t>(nrStep) * static_cast<size_t>(nrStep));

        for (int row = 0; row < nrRows; ++row)
        {
            for (int col = 0; col < nrCols; ++col)
            {
                newGrid->value[row][col] = newFlag;
                float outVal = NODATA;

                if (resampleFactor <= 1.0 || elab == aggrCenter)
                {
                    double x, y;
                    newGrid->getXY(row, col, x, y);
                    int tmpRow, tmpCol;
                    oldGrid.getRowCol(x, y, tmpRow, tmpCol);

                    if (!oldGrid.isOutOfGrid(tmpRow, tmpCol))
                    {
                        const float tmpValue = oldGrid.value[tmpRow][tmpCol];
                        if (!isEqual(tmpValue, oldFlag) && !isEqual(tmpValue, NODATA))
                            outVal = tmpValue;
                    }
                }
                else
                {
                    double x0, y0;
                    newGrid->getXY(row, col, x0, y0);
                    const double xll = x0 + halfOffset;
                    const double yll = y0 + halfOffset;

                    values.clear();
                    const int maxNrValues = nrStep * nrStep;

                    for (int i = 0; i < nrStep; ++i)
                    {
                        const double x = xll + step * i;
                        for (int j = 0; j < nrStep; ++j)
                        {
                            const double y = yll + step * j;
                            const float tmpValue = oldGrid.getValueFromXY(x, y);
                            if (!isEqual(tmpValue, oldFlag) && !isEqual(tmpValue, NODATA))
                                values.push_back(tmpValue);
                        }
                    }

                    int nrValues = static_cast<int>(values.size());
                    if (nrValues > 0 && (static_cast<float>(nrValues) / static_cast<float>(maxNrValues)) >= threshold)
                    {
                        if (elab == aggrAverage)
                            outVal = statistics::mean(values);
                        else if (elab == aggrMedian)
                            outVal = sorting::percentile(values, nrValues, 50, true);
                        else if (elab == aggrPrevailing)
                            outVal = prevailingValue(values);
                    }
                }

                if (!isEqual(outVal, NODATA))
                    newGrid->value[row][col] = outVal;
            }
        }

        gis::updateMinMaxRasterGrid(newGrid);
        newGrid->isLoaded = true;
        return true;
    }


    bool temporalYearlyInterpolation(const gis::Crit3DRasterGrid& firstGrid, const gis::Crit3DRasterGrid& secondGrid,
                                     int myYear, float minValue, float maxValue, gis::Crit3DRasterGrid* outGrid)
    {
        if (outGrid == nullptr)
            return false;
        if (! firstGrid.isLoaded || ! secondGrid.isLoaded)
            return false;
        if (firstGrid.getMapTime().isNullTime() || secondGrid.getMapTime().isNullTime())
            return false;
        if (! compareGrids(firstGrid, secondGrid))
            return false;

        const int firstYear = firstGrid.getMapTime().date.year;
        const int secondYear = secondGrid.getMapTime().date.year;

        if (firstYear == secondYear)
            return false;

        // Protezione da aliasing: se outGrid coincide con un input, usa un buffer temporaneo
        if (outGrid == &firstGrid || outGrid == &secondGrid)
        {
            Crit3DRasterGrid tmpGrid;
            if (! temporalYearlyInterpolation(firstGrid, secondGrid, myYear, minValue, maxValue, &tmpGrid))
                return false;

            return outGrid->copyGrid(tmpGrid);
        }

        if (! outGrid->initializeGrid(firstGrid))
            return false;

        outGrid->colorScale = firstGrid.colorScale;

        const float flag1 = firstGrid.header.flag;
        const float flag2 = secondGrid.header.flag;

        for (int row = 0; row < firstGrid.header.nrRows; row++)
        {
            for (int col = 0; col < firstGrid.header.nrCols; col++)
            {
                const float firstVal = firstGrid.value[row][col];
                const float secondVal = secondGrid.value[row][col];

                if (! isEqual(firstVal, flag1) && ! isEqual(secondVal, flag2))
                {
                    outGrid->value[row][col] = statistics::linearInterpolation(float(firstYear), firstVal,
                                                                               float(secondYear), secondVal, float(myYear));

                    if (! isEqual(minValue, NODATA))
                        outGrid->value[row][col] = std::max(minValue, outGrid->value[row][col]);

                    if (! isEqual(maxValue, NODATA))
                        outGrid->value[row][col] = std::min(maxValue, outGrid->value[row][col]);
                }
            }
        }

        updateMinMaxRasterGrid(outGrid);
        outGrid->setMapTime(Crit3DTime(Crit3DDate(1,1,myYear), 0));

        return true;
    }


    bool clipRasterWithRaster(const Crit3DRasterGrid* refRaster,
                              const Crit3DRasterGrid* maskRaster,
                              Crit3DRasterGrid* outputRaster)
    {
        if (refRaster == nullptr || maskRaster == nullptr || outputRaster == nullptr)
            return false;

        // initializeGrid / clear would destroy an input
        if (outputRaster == refRaster || outputRaster == maskRaster)
            return false;

        bool hasValidCell = false;
        const float maskFlag = maskRaster->header.flag;
        const auto& refHeader = refRaster->header;

        long firstRow = 0;
        long lastRow = 0;
        long firstCol = 0;
        long lastCol = 0;

        // Find the bounding box of the cells of the reference raster
        // that fall inside the mask.
        for (long row = 0; row < refHeader.nrRows; ++row)
        {
            for (long col = 0; col < refHeader.nrCols; ++col)
            {
                double x, y;
                gis::getUtmXYFromRowCol(refHeader, row, col, &x, &y);

                const float maskValue = maskRaster->getValueFromXY(x, y);

                if (isEqual(maskValue, maskFlag))
                    continue;

                if (! hasValidCell)
                {
                    firstRow = lastRow = row;
                    firstCol = lastCol = col;
                    hasValidCell = true;
                }
                else
                {
                    firstRow = std::min(firstRow, row);
                    lastRow  = std::max(lastRow, row);
                    firstCol = std::min(firstCol, col);
                    lastCol  = std::max(lastCol, col);
                }
            }
        }

        // No valid cells found.
        if (! hasValidCell)
        {
            outputRaster->clear();
            return false;
        }

        // Create the output header
        gis::Crit3DRasterHeader header = refHeader;

        header.nrRows = lastRow - firstRow + 1;
        header.nrCols = lastCol - firstCol + 1;

        header.llCorner.x = refHeader.llCorner.x + refHeader.cellSize * firstCol;
        header.llCorner.y = refHeader.llCorner.y + refHeader.cellSize * (refHeader.nrRows - lastRow - 1);

        // Initialize output raster.
        if (! outputRaster->initializeGrid(header))
        {
            outputRaster->clear();
            return false;
        }

        // Copy the clipped portion of the reference raster.
        // Cells outside the mask remain equal to the output flag.
        for (long row = firstRow; row <= lastRow; ++row)
        {
            const long outputRow = row - firstRow;
            for (long col = firstCol; col <= lastCol; ++col)
            {
                const long outputCol = col - firstCol;

                double x, y;
                gis::getUtmXYFromRowCol(refHeader, row, col, &x, &y);

                const float maskValue = maskRaster->getValueFromXY(x, y);

                if (! isEqual(maskValue, maskFlag))
                {
                    outputRaster->value[outputRow][outputCol] = refRaster->value[row][col];
                }
            }
        }

        gis::updateMinMaxRasterGrid(outputRaster);

        return true;
    }


    // replace the values ​​of the reference raster with the values ​​of the mask raster
    bool replaceRasterValues(const Crit3DRasterGrid *refRaster, const Crit3DRasterGrid *maskRaster, Crit3DRasterGrid *outputRaster)
    {
        if (refRaster == nullptr || maskRaster == nullptr || outputRaster == nullptr)
            return false;

        if (outputRaster == refRaster || outputRaster == maskRaster)
            return false;

        if (! outputRaster->initializeGrid(refRaster->header))
            return false;

        const float maskFlag = maskRaster->header.flag;

        for (long row = 0; row < refRaster->header.nrRows; row++)
        {
            for (long col = 0; col < refRaster->header.nrCols; col++)
            {
                double x, y;
                gis::getUtmXYFromRowCol(refRaster->header, row, col, &x, &y);

                const float maskValue = maskRaster->getValueFromXY(x, y);

                if (! isEqual(maskValue, maskFlag))
                    outputRaster->value[row][col] = maskValue;
                else
                    outputRaster->value[row][col] = refRaster->value[row][col];
            }
        }

        gis::updateMinMaxRasterGrid(outputRaster);

        return true;
    }


    bool deleteRangeOfValuesRaster(const gis::Crit3DRasterGrid* refRaster, float minValue, float maxValue,
                                   gis::Crit3DRasterGrid* outputRaster)
    {
        if (refRaster == nullptr || outputRaster == nullptr || outputRaster == refRaster)
            return false;

        if (! outputRaster->initializeGrid(refRaster->header))
            return false;

        const float flag = refRaster->header.flag;

        for (long row = 0; row < refRaster->header.nrRows; ++row)
        {
            for (long col = 0; col < refRaster->header.nrCols; ++col)
            {
                const float value = refRaster->value[row][col];

                if (! isEqual(value, flag) && (value < minValue || value > maxValue))
                {
                    outputRaster->value[row][col] = value;
                }
            }
        }

        gis::updateMinMaxRasterGrid(outputRaster);
        return true;
    }


    // return nr of valid cells and avg value
    bool rasterSummary(const Crit3DRasterGrid *myGrid, int &nrValids, float &avgValue, std::string &errorStr)
    {
        // initialize
        nrValids = 0;
        avgValue = NODATA;

        if ((myGrid == nullptr) || (! myGrid->isLoaded))
        {
            errorStr = "The raster is null or hasn't been loaded correctly.";
            return false;
        }

        double currentSum = 0.0;
        for (int row = 0; row < myGrid->header.nrRows; row++)
        {
            const float* rowPtr = myGrid->value[row];
            for (int col = 0; col < myGrid->header.nrCols; col++)
            {
                const float value = rowPtr[col];

                if (! isEqual(value, myGrid->header.flag)  && ! isEqual(value, NODATA))
                {
                    currentSum += (double)value;
                    nrValids++;
                }
            }
        }

        if (nrValids == 0)
        {
            errorStr = "No values.";
            return false;
        }

        avgValue = float(currentSum / nrValids);

        return true;
    }


    // assume integer values (categories)
    std::vector<int> extractUniqueValues(const Crit3DRasterGrid& raster)
    {
        std::set<int> uniqueValues;
        int flagInt = int(raster.header.flag);

        for (int row = 0; row < raster.header.nrRows; row++)
        {
            for (int col = 0; col < raster.header.nrCols; col++)
            {
                int valueInt = int(raster.value[row][col]);
                if (valueInt != flagInt)
                uniqueValues.insert(valueInt);
            }
        }

        return std::vector<int>(uniqueValues.begin(), uniqueValues.end());
    }


    /*!
     * \brief returns the minimum value of neighboring cells.
     * if no neighbors are valid, returns NODATA
     */
    float getNeighboursMinimumValue(const Crit3DRasterGrid& raster, int row, int col)
    {
        if (raster.isOutOfGrid(row, col))
            return NODATA;

        float minimum = NODATA;
        for (int r = -1; r <= 1; r++)
        {
            for (int c = -1; c <= 1; c++)
            {
                if (r != 0 || c != 0)
                {
                    float value = raster.getValueFromRowCol(row+r, col+c);

                    if (! isEqual(value, raster.header.flag))
                        if (minimum == NODATA || value < minimum)
                            minimum = value;
                }
            }
        }

        return minimum;
    }


    /*!
    * \brief crop raster using bounding box
    */
    bool cropRaster(const Crit3DRasterGrid* inputRaster, Crit3DRasterGrid* outputRaster,
                    int zoneNumber, const Crit3DGeoPoint& topLeft, const Crit3DGeoPoint& bottomRight)
    {
        if (inputRaster == nullptr || outputRaster == nullptr)
            return false;

        if (inputRaster == outputRaster)
            return false;

        const auto& inHeader = inputRaster->header;

        if (inHeader.nrRows <= 0 || inHeader.nrCols <= 0)
            return false;

        // Convert bounding-box corners from geographic to UTM coordinates
        const Crit3DGeoPoint corners[4] = {
            topLeft, bottomRight,
            Crit3DGeoPoint(topLeft.latitude, bottomRight.longitude),
            Crit3DGeoPoint(bottomRight.latitude, topLeft.longitude) };

        int firstRow = INT_MAX, lastRow = INT_MIN, firstCol = INT_MAX, lastCol = INT_MIN;
        for (const auto& corner : corners)
        {
            Crit3DUtmPoint p;
            getUtmFromLatLon(zoneNumber, corner, &p);
            int row, col;
            inputRaster->getRowCol(p.x, p.y, row, col);
            firstRow = std::min(firstRow, row);  lastRow = std::max(lastRow, row);
            firstCol = std::min(firstCol, col);  lastCol = std::max(lastCol, col);
        }

        // Check whether the bounding box intersects the raster
        if (lastRow < 0 || firstRow >= inHeader.nrRows ||
            lastCol < 0 || firstCol >= inHeader.nrCols)
            return false;

        // Limit the bounding box to the input raster
        firstRow = std::clamp(firstRow, 0, inHeader.nrRows - 1);
        lastRow  = std::clamp(lastRow,  0, inHeader.nrRows - 1);
        firstCol = std::clamp(firstCol, 0, inHeader.nrCols - 1);
        lastCol  = std::clamp(lastCol,  0, inHeader.nrCols - 1);

        const int newRows = lastRow - firstRow + 1;
        const int newCols = lastCol - firstCol + 1;

        // Create output header from the input header.
        gis::Crit3DRasterHeader outHeader = inHeader;

        outHeader.nrRows = newRows;
        outHeader.nrCols = newCols;

        // Update lower-left corner
        outHeader.llCorner.x = inHeader.llCorner.x + firstCol * inHeader.cellSize;

        outHeader.llCorner.y = inHeader.llCorner.y + (inHeader.nrRows - lastRow - 1) * inHeader.cellSize;

        // Initialize output raster
        if (! outputRaster->initializeGrid(outHeader))
            return false;

        // Copy raster values
        for (int row = 0; row < newRows; ++row)
        {
            for (int col = 0; col < newCols; ++col)
            {
                outputRaster->value[row][col] =
                    inputRaster->value[firstRow + row][firstCol + col];
            }
        }

        updateMinMaxRasterGrid(outputRaster);

        return true;
    }


    /*!
     * \brief resizeRasterCutEmptyFrame
     * remove the empty edges of a raster
     */
    bool resizeRasterCutEmptyFrame(const Crit3DRasterGrid* inputRaster,
                                   Crit3DRasterGrid* outputRaster, std::string& errorStr)
    {
        errorStr.clear();

        if (inputRaster == nullptr || outputRaster == nullptr)
        {
            errorStr = "Invalid raster pointer.";
            return false;
        }

        if (inputRaster == outputRaster)
        {
            errorStr = "Input and output raster must differ.";
            return false;
        }

        if (! inputRaster->isLoaded || inputRaster->value == nullptr)
        {
            errorStr = "Input raster is not loaded.";
            return false;
        }

        const auto& inHeader = inputRaster->header;

        const int rows = inHeader.nrRows;
        const int cols = inHeader.nrCols;

        if (rows <= 0 || cols <= 0)
        {
            errorStr = "Invalid input raster dimensions.";
            return false;
        }

        const float flag = inHeader.flag;

        int row0 = rows - 1;
        int row1 = 0;
        int col0 = cols - 1;
        int col1 = 0;

        bool containsData = false;

        // search valid-data bounds
        for (int r = 0; r < rows; ++r)
        {
            for (int c = 0; c < cols; ++c)
            {
                if (! isEqual(inputRaster->value[r][c], flag))
                {
                    row0 = std::min(row0, r);
                    row1 = std::max(row1, r);

                    col0 = std::min(col0, c);
                    col1 = std::max(col1, c);

                    containsData = true;
                }
            }
        }

        if (! containsData)
        {
            errorStr = "Raster contains only empty values.";
            return false;
        }

        const int newRows = row1 - row0 + 1;
        const int newCols = col1 - col0 + 1;

        // copy entire header first
        auto outHeader = inHeader;

        // set new values
        outHeader.nrRows = newRows;
        outHeader.nrCols = newCols;

        outHeader.llCorner.x = inHeader.llCorner.x + col0 * inHeader.cellSize;
        outHeader.llCorner.y = inHeader.llCorner.y + (inHeader.nrRows - row1 - 1) * inHeader.cellSize;

        if (! outputRaster->initializeGrid(outHeader))
        {
            errorStr = "Memory error.";
            return false;
        }

        // copy values
        for (int r = 0; r < newRows; ++r)
        {
            for (int c = 0; c < newCols; ++c)
            {
                outputRaster->value[r][c] = inputRaster->value[r + row0][c + col0];
            }
        }

        updateMinMaxRasterGrid(outputRaster);

        return true;
    }


    long countValidCells(const gis::Crit3DRasterGrid& grid)
    {
        if (!grid.isLoaded || grid.value == nullptr)
            return 0;

        const float flag = grid.header.flag;
        const int nrRows = grid.header.nrRows;
        const int nrCols = grid.header.nrCols;
        long count = 0;

        for (int r = 0; r < nrRows; ++r)
        {
            for (int c = 0; c < nrCols; ++c)
                if (!isEqual(grid.value[r][c], flag))
                    ++count;
        }

        return count;
    }

}
