/*!
    \file watershed.cpp

    \abstract watershed delineation (priority-flood + D8) and DEM conditioning (depression breaching)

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
#include <algorithm>
#include <queue>
#include <vector>
#include <cstdint>
#include <functional>
#include <string>
#include <limits>

#include "commonConstants.h"
#include "basicMath.h"
#include "watershed.h"


namespace
{
    // D8 neighbours: the opposite of direction k is (7 - k)
    const int D8_DR[8] = {-1, -1, -1,  0, 0,  1, 1, 1};
    const int D8_DC[8] = {-1,  0,  1, -1, 1, -1, 0, 1};
    const uint8_t NO_DIRECTION = 255;
    const double SQRT2 = 1.4142135623730951;
}


namespace gis
{
    /*!
     * \brief extractBasin_old
     * extracts a basin with the old method (upstream growth + cleaning),
     * repeated up to 3 times or until the basin no longer changes
     */
    bool extractBasin_old(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                      double xClosure, double yClosure, std::string& errorStr)
    {
        errorStr.clear();

        if (!dem.isLoaded || dem.value == nullptr)
        {
            errorStr = "DEM is not loaded.";
            return false;
        }

        constexpr int nrExtraction = 3;
        Crit3DRasterGrid stepInput;

        for (int i = 0; i < nrExtraction; ++i)
        {
            const Crit3DRasterGrid& currentDem = (i == 0) ? dem : stepInput;
            const size_t validBefore = countValidCells(currentDem);

            if (!extractBasin_singleStep(currentDem, outputRaster, xClosure, yClosure, errorStr))
                return false;

            const size_t validAfter = countValidCells(outputRaster);
            if (validAfter == validBefore)
                break;

            if (i < nrExtraction - 1)
            {
                if (!stepInput.copyGrid(outputRaster))
                {
                    errorStr = "Memory error: copy basin raster.";
                    return false;
                }
            }
        }

        return true;
    }


    /*!
    * \brief extractBasin_singleStep
    * extract a basin from a digital terrain model
    * starting from the closure point (xClosure, yClosure)
    */
    bool extractBasin_singleStep(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                                 double xClosure, double yClosure, std::string& errorStr)
    {
        errorStr.clear();

        if (! dem.isLoaded || dem.value == nullptr)
        {
            errorStr = "DEM is not loaded.";
            return false;
        }

        const float demFlag = dem.header.flag;
        const int nrRows = dem.header.nrRows;
        const int nrCols = dem.header.nrCols;

        // check closure point
        int rowClosure, colClosure;
        dem.getRowCol(xClosure, yClosure, rowClosure, colClosure);

        if (dem.isOutOfGrid(rowClosure, colClosure) || isEqual(dem.value[rowClosure][colClosure], demFlag))
        {
            errorStr = "Wrong closure point.";
            return false;
        }

        const float refValue = dem.value[rowClosure][colClosure];

        // vertical tolerance [m]: proportional to the cell size
        const float threshold = float(dem.header.cellSize * 0.01);

        // initialize new raster (basin)
        Crit3DRasterGrid basinRaster;
        if (! basinRaster.initializeGrid(dem.header))
        {
            errorStr = "Memory error: basin raster.";
            return false;
        }
        const float flag = basinRaster.header.flag;

        basinRaster.value[rowClosure][colClosure] = refValue;

        // *** step 1: adds points with higher topographic elevation (window of +- side cells)
        const int side = 5;
        std::vector<int> rowList{rowClosure}, colList{colClosure};
        std::vector<int> newRowList, newColList;

        while (! rowList.empty())
        {
            for (size_t i = 0; i < rowList.size(); ++i)
            {
                const int row = rowList[i];
                const int col = colList[i];
                const float currentElevation = basinRaster.value[row][col];

                // window limited to the grid: no bound checks inside
                const int r0 = std::max(row - side, 0), r1 = std::min(row + side, nrRows - 1);
                const int c0 = std::max(col - side, 0), c1 = std::min(col + side, nrCols - 1);

                for (int r = r0; r <= r1; ++r)
                {
                    const float* demRow = dem.value[r];
                    float* basinRow = basinRaster.value[r];

                    for (int c = c0; c <= c1; ++c)
                    {
                        const float z = demRow[c];
                        if (isEqual(z, demFlag) || z < refValue || z <= currentElevation - threshold)
                            continue;

                        if (isEqual(basinRow[c], flag))
                        {
                            basinRow[c] = z;
                            newRowList.push_back(r);
                            newColList.push_back(c);
                        }
                    }
                }
            }

            rowList.swap(newRowList);
            colList.swap(newColList);
            newRowList.clear();
            newColList.clear();
        }

        // *** step 2: add terrain depressions
        if (! addTerrainDepressions(dem, basinRaster))
        {
            errorStr = "Error in adding terrain depressions.";
            return false;
        }

        // *** step 3: clean the basin
        // 3.1) remove points relating to other basins
        if (! cleanBasin_simple(dem, basinRaster, xClosure, yClosure))
        {
            errorStr = "Error in cleaning the basin.";
            return false;
        }

        // 3.2) remove disconnected areas
        if (! removeDisconnectedAreas(basinRaster, rowClosure, colClosure))
        {
            errorStr = "The closure point has been removed from the basin.";
            return false;
        }

        // 3.3) delete empty frames and copy the output raster
        return resizeRasterCutEmptyFrame(&basinRaster, &outputRaster, errorStr);
    }


    /*!
    * \brief addTerrainDepressions
    * adds to the basin the empty cells enclosed by the basin (terrain depressions):
    * the empty cells connected to the raster edge (4-connectivity) are outside,
    * the other empty cells take the DEM value
    * warning: basinRaster and DEM must have the same header
    */
    bool addTerrainDepressions(const Crit3DRasterGrid& dem, Crit3DRasterGrid& basinRaster)
    {
        if (! dem.isLoaded || ! basinRaster.isLoaded
            || dem.value == nullptr || basinRaster.value == nullptr)
            return false;

        if (basinRaster.header.nrRows != dem.header.nrRows ||
            basinRaster.header.nrCols != dem.header.nrCols)
            return false;

        const int nrRows = basinRaster.header.nrRows;
        const int nrCols = basinRaster.header.nrCols;
        const float flag = basinRaster.header.flag;
        const float demFlag = dem.header.flag;

        auto getIndex = [nrCols](int row, int col) { return size_t(row) * size_t(nrCols) + size_t(col); };
        auto isEmpty = [&](int row, int col) { return isEqual(basinRaster.value[row][col], flag); };

        std::vector<uint8_t> isOutside(size_t(nrRows) * size_t(nrCols), 0);
        std::vector<size_t> stack;

        auto addSeed = [&](int row, int col)
        {
            const size_t i = getIndex(row, col);
            if (isEmpty(row, col) && ! isOutside[i])
            {
                isOutside[i] = 1;
                stack.push_back(i);
            }
        };

        // seeds: empty cells on the raster edge
        for (int row = 0; row < nrRows; ++row)
        {
            addSeed(row, 0);
            addSeed(row, nrCols - 1);
        }
        for (int col = 0; col < nrCols; ++col)
        {
            addSeed(0, col);
            addSeed(nrRows - 1, col);
        }

        // flood fill of the empty cells connected to the edge (4-connectivity:
        // the basin is 8-connected, so its complement must be 4-connected)
        static const int dr4[4] = {-1, 1, 0, 0};
        static const int dc4[4] = { 0, 0, -1, 1};

        while (! stack.empty())
        {
            const size_t i = stack.back();
            stack.pop_back();
            const int row = int(i / nrCols);
            const int col = int(i % nrCols);

            for (int k = 0; k < 4; ++k)
            {
                const int nr = row + dr4[k];
                const int nc = col + dc4[k];
                if (! basinRaster.isOutOfGrid(nr, nc))
                    addSeed(nr, nc);
            }
        }

        // enclosed empty cells: terrain depressions (only valid DEM values)
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
            {
                if (! isEmpty(row, col) || isOutside[getIndex(row, col)])
                    continue;

                const float z = dem.value[row][col];
                if (! isEqual(z, demFlag))
                    basinRaster.value[row][col] = z;
            }

        return true;
    }


    /*!
    * \brief removeDisconnectedAreas
    * keeps only the connected area (8-connectivity) of the raster that contains the closure point
    * \return false if the closure point is out of grid or on a nodata cell
    */
    bool removeDisconnectedAreas(Crit3DRasterGrid& basinRaster, int rowClosure, int colClosure)
    {
        if (! basinRaster.isLoaded || basinRaster.value == nullptr)
            return false;

        const int nrRows = basinRaster.header.nrRows;
        const int nrCols = basinRaster.header.nrCols;
        const float flag = basinRaster.header.flag;

        auto isValid = [&](int row, int col)
        {
            return ! basinRaster.isOutOfGrid(row, col) && ! isEqual(basinRaster.value[row][col], flag);
        };

        if (! isValid(rowClosure, colClosure))
            return false;

        auto getIndex = [nrCols](int row, int col)
        {
            return size_t(row) * size_t(nrCols) + size_t(col);
        };

        const size_t nrCells = size_t(nrRows) * size_t(nrCols);

        // flood fill from the closure point
        std::vector<uint8_t> isConnected(nrCells, 0);
        std::vector<size_t> stack;

        isConnected[getIndex(rowClosure, colClosure)] = 1;
        stack.push_back(getIndex(rowClosure, colClosure));

        while (! stack.empty())
        {
            const size_t i = stack.back();
            stack.pop_back();

            const int row = int(i / nrCols);
            const int col = int(i % nrCols);

            for (int k = 0; k < 8; ++k)
            {
                const int nr = row + D8_DR[k];
                const int nc = col + D8_DC[k];
                if (! isValid(nr, nc))
                    continue;

                const size_t j = getIndex(nr, nc);
                if (! isConnected[j])
                {
                    isConnected[j] = 1;
                    stack.push_back(j);
                }
            }
        }

        // remove the disconnected islands
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (! isConnected[getIndex(row, col)])
                    basinRaster.value[row][col] = flag;

        return true;
    }


    /*!
    * \brief cleanBasin_simple
    * removes the cells whose descent path leaves the basin.
    *
    * Each cell descends towards its steepest D8 neighbour (strictly lower). The descent stops:
    * - near the closure point (distance <= 2 cells): the cell is kept;
    * - in a depression or a flat area (no lower neighbour), wherever it is: the cell is kept;
    * - when it enters a cell outside the basin: the cell is removed.
    *
    * The path from a cell depends only on the DEM, so the result of each cell is computed once
    * and reused by all the paths that cross it: O(N) instead of O(N * path length).
    * The result does not depend on the scan order.
    * warning: DEM and outputRaster must have the same header
    */
    bool cleanBasin_simple(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                           double xClosure, double yClosure)
    {
        const int nrRows = outputRaster.header.nrRows;
        const int nrCols = outputRaster.header.nrCols;

        if (outputRaster.value == nullptr || dem.value == nullptr || nrRows <= 0 || nrCols <= 0)
            return false;

        if (dem.header.nrRows != nrRows || dem.header.nrCols != nrCols)
            return false;

        const float flag = outputRaster.header.flag;
        const float demFlag = dem.header.flag;
        const double threshold = outputRaster.header.cellSize * 2.0;
        const double threshold2 = threshold * threshold;

        enum : uint8_t { UNKNOWN = 0, KEEP = 1, REMOVE = 2 };

        const size_t nrCells = size_t(nrRows) * size_t(nrCols);

        // basin mask at the start (it is not modified during the computation)        
        std::vector<uint8_t> isInBasin(nrCells, 0);
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (! isEqual(outputRaster.value[row][col], flag))
                    isInBasin[size_t(row) * nrCols + col] = 1;

        std::vector<uint8_t> state(nrCells, UNKNOWN);

        auto isNearClosure = [&](int row, int col) -> bool
        {
            double x, y;
            dem.getXY(row, col, x, y);
            const double dx = x - xClosure;
            const double dy = y - yClosure;

            return (dx * dx + dy * dy) <= threshold2;
        };

        // steepest D8 neighbour strictly lower than refValue
        auto steepestNeighbour = [&](int row, int col, float refValue, int& nextRow, int& nextCol) -> bool
        {
            double bestSlope = 0.0;

            for (int k = 0; k < 8; ++k)
            {
                const int nr = row + D8_DR[k];
                const int nc = col + D8_DC[k];
                if (dem.isOutOfGrid(nr, nc))
                    continue;

                const float z = dem.value[nr][nc];
                if (isEqual(z, demFlag) || z >= refValue)
                    continue;

                const double distance = (D8_DR[k] != 0 && D8_DC[k] != 0) ? SQRT2 : 1.0;
                const double slope = (static_cast<double>(refValue) - static_cast<double>(z)) / distance;
                if (slope > bestSlope)
                {
                    bestSlope = slope;
                    nextRow = nr;
                    nextCol = nc;
                }
            }

            return (bestSlope > 0.0);
        };

        // one step of the descent from a cell of the basin:
        // returns KEEP / REMOVE if the descent ends here, UNKNOWN if it continues in (nextRow, nextCol)
        auto step = [&](int row, int col, float refValue, int& nextRow, int& nextCol) -> uint8_t
        {
            if (isNearClosure(row, col))
                return KEEP;

            if (!steepestNeighbour(row, col, refValue, nextRow, nextCol))
                return KEEP;                                        // depression or flat

            if (!isInBasin[size_t(nextRow) * nrCols + nextCol])
                return REMOVE;                                      // the path leaves the basin

            return UNKNOWN;
        };

        // resolves the state of a basin cell, descending with the DEM elevation
        std::vector<size_t> path;
        auto resolve = [&](int row, int col) -> uint8_t
        {
            path.clear();
            uint8_t result = UNKNOWN;

            while (true)
            {
                const size_t index = size_t(row) * nrCols + col;
                if (state[index] != UNKNOWN)
                {
                    result = state[index];
                    break;
                }

                path.push_back(index);

                int nextRow, nextCol;
                result = step(row, col, dem.value[row][col], nextRow, nextCol);
                if (result != UNKNOWN)
                    break;

                row = nextRow;
                col = nextCol;
            }

            // the descent is deterministic: all the cells of the path share the result
            for (const size_t index : path)
                state[index] = result;

            return result;
        };

        // the first step starts from the value of outputRaster (as before);
        // the following steps use the DEM elevation
        std::vector<uint8_t> isRemoved(nrCells, 0);
        for (int row = 0; row < nrRows; ++row)
        {
            for (int col = 0; col < nrCols; ++col)
            {
                const size_t index = size_t(row) * nrCols + col;
                if (! isInBasin[index])
                    continue;

                const float originValue = outputRaster.value[row][col];
                uint8_t result;

                if (originValue == dem.value[row][col])
                {
                    result = resolve(row, col);
                }
                else
                {
                    int nextRow, nextCol;
                    result = step(row, col, originValue, nextRow, nextCol);
                    if (result == UNKNOWN)
                        result = resolve(nextRow, nextCol);
                }

                if (result == REMOVE)
                    isRemoved[index] = 1;
            }
        }

        // output raster
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (isRemoved[size_t(row) * nrCols + col])
                    outputRaster.value[row][col] = flag;

        return true;
    }


    /*!
     * \brief extractBasin
     * extracts the watershed draining into the closure point (xClosure, yClosure).
     *
     * Algorithm:
     * 1. depression filling with priority-flood + epsilon (Barnes et al., 2014):
     *    pits are filled and flats receive a minimal gradient towards the outlet,
     *    so that every cell has a downstream path to the grid boundary
     *    (seeds: valid cells on the grid edge or adjacent to nodata);
     * 2. D8 steepest-descent flow direction on the filled DEM;
     * 3. optional snapping of the closure point to the cell with maximum
     *    flow accumulation within snapRadius cells;
     * 4. upstream traversal from the outlet: a cell belongs to the basin
     *    if its D8 path reaches the outlet.
     *
     * The output contains the original (not filled) DEM values on the basin cells
     * and the header flag elsewhere; the empty frame around the basin is removed.
     *
     * \param dem           digital elevation model
     * \param outputRaster  [out] basin raster, cropped to the basin extent
     * \param xClosure      x coordinate of the closure point [m, same CRS as dem]
     * \param yClosure      y coordinate of the closure point [m, same CRS as dem]
     * \param snapRadius    search radius [cells] to move the closure point onto
     *                      the drainage network (0 = no snapping)
     *
     * \return false if the dem is not loaded, the closure point is outside the grid
     *         or on a nodata cell, or the output raster cannot be created
     *
     * \note the filled DEM is used only to compute the flow directions:
     *       elevations in the output are not modified.
     * \see R. Barnes, C. Lehman, D. Mulla (2014), "Priority-flood: An optimal
     *      depression-filling and watershed-labeling algorithm for digital elevation
     *      models", Computers & Geosciences 62, 117-127.
     */
    bool extractBasin(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                    double xClosure, double yClosure, int snapRadius, std::string &errorStr)
    {
        errorStr.clear();

        if (! dem.isLoaded || dem.value == nullptr)
        {
            errorStr = "DEM is not loaded.";
            return false;
        }

        const int nrRows = dem.header.nrRows;
        const int nrCols = dem.header.nrCols;
        const float flag = dem.header.flag;
        const size_t nrCells = size_t(nrRows) * size_t(nrCols);

        auto index = [nrCols](int row, int col) { return size_t(row) * size_t(nrCols) + size_t(col); };
        auto isValid = [&](int row, int col)
        {
            return ! dem.isOutOfGrid(row, col) && ! isEqual(dem.value[row][col], flag);
        };

        int closureRow, closureCol;
        dem.getRowCol(xClosure, yClosure, closureRow, closureCol);
        if (! isValid(closureRow, closureCol))
        {
            errorStr = "Point is out of grid.";
            return false;
        }

        // 1. priority-flood + epsilon (Barnes et al., 2014):
        //    fills the depressions and gives the flats a minimal gradient towards the outlet
        std::vector<double> filled(nrCells, 0.);
        std::vector<uint8_t> isVisited(nrCells, 0);
        std::vector<size_t> order;              // pop order: non-decreasing filled elevation
        order.reserve(nrCells);

        using Node = std::pair<double, size_t>;
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> openCells;

        // seeds: valid cells on the grid edge or next to nodata
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (isBoundary(dem, row, col))
                {
                    const size_t i = index(row, col);
                    filled[i] = dem.value[row][col];
                    isVisited[i] = 1;
                    openCells.push({filled[i], i});
                }

        while (! openCells.empty())
        {
            const size_t i = openCells.top().second;
            openCells.pop();
            order.push_back(i);

            const int row = int(i / nrCols);
            const int col = int(i % nrCols);

            for (int k = 0; k < 8; ++k)
            {
                const int nr = row + D8_DR[k];
                const int nc = col + D8_DC[k];
                if (! isValid(nr, nc))
                    continue;

                const size_t j = index(nr, nc);
                if (isVisited[j])
                    continue;

                isVisited[j] = 1;
                const double z = dem.value[nr][nc];
                filled[j] = (z > filled[i]) ? z : std::nextafter(filled[i], HUGE_VAL);
                openCells.push({filled[j], j});
            }
        }

        // 2. D8 steepest descent on the filled DEM
        //    (every cell that is not a seed has at least one strictly lower neighbour)
        std::vector<uint8_t> direction(nrCells, NO_DIRECTION);
        for (const size_t i : order)
        {
            const int row = int(i / nrCols);
            const int col = int(i % nrCols);
            double bestSlope = 0.;

            for (int k = 0; k < 8; ++k)
            {
                const int nr = row + D8_DR[k];
                const int nc = col + D8_DC[k];
                if (! isValid(nr, nc))
                    continue;

                const double distance = (D8_DR[k] != 0 && D8_DC[k] != 0) ? SQRT2 : 1.;
                const double slope = (filled[i] - filled[index(nr, nc)]) / distance;
                if (slope > bestSlope)
                {
                    bestSlope = slope;
                    direction[i] = uint8_t(k);
                }
            }
        }

        // 3. optional: move the closure point on the cell with maximum flow accumulation
        int outletRow = closureRow;
        int outletCol = closureCol;
        if (snapRadius > 0)
        {
            // reverse pop order = upstream before downstream
            std::vector<uint32_t> accumulation(nrCells, 0);
            for (auto it = order.rbegin(); it != order.rend(); ++it)
            {
                const size_t i = *it;
                accumulation[i] += 1;
                if (direction[i] != NO_DIRECTION)
                {
                    const int k = direction[i];
                    const size_t j = index(int(i / nrCols) + D8_DR[k], int(i % nrCols) + D8_DC[k]);
                    accumulation[j] += accumulation[i];
                }
            }

            uint32_t maxAccumulation = accumulation[index(closureRow, closureCol)];
            for (int r = -snapRadius; r <= snapRadius; ++r)
                for (int c = -snapRadius; c <= snapRadius; ++c)
                {
                    const int row = closureRow + r;
                    const int col = closureCol + c;
                    if (isValid(row, col) && accumulation[index(row, col)] > maxAccumulation)
                    {
                        maxAccumulation = accumulation[index(row, col)];
                        outletRow = row;
                        outletCol = col;
                    }
                }
        }

        // 4. upstream traversal from the outlet: keeps the cells that drain into it
        std::vector<uint8_t> isInBasin(nrCells, 0);
        std::vector<size_t> stack;
        const size_t outlet = index(outletRow, outletCol);
        isInBasin[outlet] = 1;
        stack.push_back(outlet);

        while (! stack.empty())
        {
            const size_t i = stack.back();
            stack.pop_back();
            const int row = int(i / nrCols);
            const int col = int(i % nrCols);

            for (int k = 0; k < 8; ++k)
            {
                const int nr = row + D8_DR[k];
                const int nc = col + D8_DC[k];
                if (! isValid(nr, nc))
                    continue;

                const size_t j = index(nr, nc);
                // the neighbour in direction k drains here if it points in the opposite direction
                if (! isInBasin[j] && direction[j] == 7 - k)
                {
                    isInBasin[j] = 1;
                    stack.push_back(j);
                }
            }
        }

        // 5. output: original DEM values on the basin cells, empty frame removed
        Crit3DRasterGrid basinRaster;
        if (! basinRaster.initializeGrid(dem.header))
        {
            errorStr = "Memory error: basin raster.";
            return false;
        }

        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (isInBasin[index(row, col)])
                    basinRaster.value[row][col] = dem.value[row][col];

        return resizeRasterCutEmptyFrame(&basinRaster, &outputRaster, errorStr);
    }


    // TODO
    bool computeWaterRunoffPath(const Crit3DRasterGrid& inputRaster, Crit3DRasterGrid& outputRaster, double xStart, double yStart)
    {
        outputRaster.initializeGrid(inputRaster);

        // set first value
        int row, col;
        inputRaster.getRowCol(xStart, yStart, row, col);
        if (! inputRaster.isOutOfGrid(row, col))
            outputRaster.value[row][col] = 0.;

        // todo

        return true;
    }


    /*!
     * \brief breachDepressions
     * removes DEM artifacts that block the drainage (bridges, embankments, culverts) by carving
     * least-cost channels from each local minimum to a cell that drains not higher (Lindsay, 2016).
     * Channels are limited in depth and length: real depressions are left to the filling (extractBasin).
     * Internal nodata holes are walls, not outlets.
     *
     * \param maxBreachDepth   [m] maximum lowering of a cell
     * \param maxBreachLength  [cells] maximum number of lowered cells of a channel
     * \param minElevation     [m] pits below this elevation are not breached (NODATA = no limit)
     * \param breachMap        [out] optional: lowering of the modified cells [m] (nullptr = not computed)
     * \param nrBreached       [out] drained pits
     * \param nrNotBreached    [out] pits left to the filling
     *
     * \see J.B. Lindsay (2016), "Efficient hybrid breaching-filling sink removal methods for flow path
     *      enforcement in digital elevation models", Hydrological Processes 30(6), 846-857.
     * \see R. Barnes, C. Lehman, D. Mulla (2014), "Priority-flood: An optimal depression-filling and
     *      watershed-labeling algorithm for digital elevation models", Computers & Geosciences 62, 117-127.
     */
    bool breachDepressions(const Crit3DRasterGrid& dem, Crit3DRasterGrid& outputRaster,
                           float maxBreachDepth, int maxBreachLength, float minElevation,
                           Crit3DRasterGrid* breachMap,
                           int& nrBreached, int& nrNotBreached, std::string& errorStr)
    {
        nrBreached = 0;
        nrNotBreached = 0;
        errorStr.clear();

        if (! dem.isLoaded || dem.value == nullptr)
        {
            errorStr = "DEM is not loaded.";
            return false;
        }
        if (&outputRaster == &dem || breachMap == &dem || breachMap == &outputRaster)
        {
            errorStr = "Input and output rasters must differ.";
            return false;
        }
        if (maxBreachDepth <= 0.f || maxBreachLength < 1)
        {
            errorStr = "Wrong breach parameters.";
            return false;
        }
        if (! outputRaster.copyGrid(dem))
        {
            errorStr = "Memory error.";
            return false;
        }

        const int nrRows = dem.header.nrRows;
        const int nrCols = dem.header.nrCols;
        const float flag = dem.header.flag;
        const size_t nrCells = size_t(nrRows) * size_t(nrCols);

        auto index = [nrCols](int row, int col) { return size_t(row) * size_t(nrCols) + size_t(col); };
        auto elevation = [&](size_t i) -> float& { return outputRaster.value[i / nrCols][i % nrCols]; };
        auto originalElevation = [&](size_t i) { return dem.value[i / nrCols][i % nrCols]; };

        // valid cells of the input DEM
        std::vector<uint8_t> isValidCell(nrCells, 0);
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
                if (! isEqual(dem.value[row][col], flag))
                    isValidCell[index(row, col)] = 1;

        auto isValid = [&](int row, int col)
        {
            return ! dem.isOutOfGrid(row, col) && isValidCell[index(row, col)];
        };

        // ---------------------------------------------------------------------
        // 1. outlets
        // ---------------------------------------------------------------------

        // external nodata: nodata cells connected to the grid edge (4-connectivity)
        std::vector<uint8_t> isExternal(nrCells, 0);
        std::vector<size_t> stack;
        {
            auto addExternal = [&](int row, int col)
            {
                const size_t i = index(row, col);
                if (! isValidCell[i] && ! isExternal[i])
                {
                    isExternal[i] = 1;
                    stack.push_back(i);
                }
            };

            for (int row = 0; row < nrRows; ++row)
            {
                addExternal(row, 0);
                addExternal(row, nrCols - 1);
            }
            for (int col = 0; col < nrCols; ++col)
            {
                addExternal(0, col);
                addExternal(nrRows - 1, col);
            }

            static const int dr4[4] = {-1, 1, 0, 0};
            static const int dc4[4] = { 0, 0, -1, 1};

            while (! stack.empty())
            {
                const size_t i = stack.back();
                stack.pop_back();
                const int row = int(i / nrCols);
                const int col = int(i % nrCols);

                for (int k = 0; k < 4; ++k)
                {
                    const int nr = row + dr4[k];
                    const int nc = col + dc4[k];
                    if (! dem.isOutOfGrid(nr, nc))
                        addExternal(nr, nc);
                }
            }
        }

        // outlets: valid cells on the grid edge or next to external nodata
        std::vector<uint8_t> isOutlet(nrCells, 0);
        for (int row = 0; row < nrRows; ++row)
            for (int col = 0; col < nrCols; ++col)
            {
                if (! isValid(row, col))
                    continue;

                for (int k = 0; k < 8; ++k)
                {
                    const int nr = row + D8_DR[k];
                    const int nc = col + D8_DC[k];
                    if (dem.isOutOfGrid(nr, nc) || isExternal[index(nr, nc)])
                    {
                        isOutlet[index(row, col)] = 1;
                        break;
                    }
                }
            }

        // ---------------------------------------------------------------------
        // 2. spill level of each cell: priority-flood without epsilon
        // ---------------------------------------------------------------------
        constexpr float NO_SPILL = std::numeric_limits<float>::max();

        std::vector<float> filled(nrCells, NO_SPILL);
        std::vector<uint8_t> isVisited(nrCells, 0);

        using Node = std::pair<float, size_t>;
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> openCells;

        for (size_t i = 0; i < nrCells; ++i)
            if (isOutlet[i])
            {
                filled[i] = elevation(i);
                isVisited[i] = 1;
                openCells.push({filled[i], i});
            }

        while (! openCells.empty())
        {
            const size_t i = openCells.top().second;
            openCells.pop();
            const int row = int(i / nrCols);
            const int col = int(i % nrCols);

            for (int k = 0; k < 8; ++k)
            {
                const int nr = row + D8_DR[k];
                const int nc = col + D8_DC[k];
                if (! isValid(nr, nc))
                    continue;

                const size_t j = index(nr, nc);
                if (isVisited[j])
                    continue;

                isVisited[j] = 1;
                filled[j] = std::max(elevation(j), filled[i]);
                openCells.push({filled[j], j});
            }
        }
        // valid cells never reached (enclosed by internal nodata only) keep NO_SPILL

        // ---------------------------------------------------------------------
        // 3. pits: flat areas of raised cells (same elevation) with no lower neighbour
        // ---------------------------------------------------------------------
        struct Pit
        {
            float z;
            size_t first;       // first cell in pitCells
            size_t count;       // number of cells
        };

        std::vector<Pit> pits;
        std::vector<size_t> pitCells;
        std::vector<uint8_t> isLabeled(nrCells, 0);
        std::vector<size_t> region;

        for (size_t start = 0; start < nrCells; ++start)
        {
            if (! isValidCell[start] || isLabeled[start] || ! (filled[start] > elevation(start)))
                continue;

            const float zRegion = elevation(start);
            bool hasLowerNeighbour = false;
            region.clear();
            isLabeled[start] = 1;
            stack.push_back(start);

            while (! stack.empty())
            {
                const size_t i = stack.back();
                stack.pop_back();
                region.push_back(i);
                const int row = int(i / nrCols);
                const int col = int(i % nrCols);

                for (int k = 0; k < 8; ++k)
                {
                    const int nr = row + D8_DR[k];
                    const int nc = col + D8_DC[k];
                    if (! isValid(nr, nc))
                        continue;

                    const size_t j = index(nr, nc);
                    const float zj = elevation(j);
                    if (zj < zRegion)
                    {
                        hasLowerNeighbour = true;
                    }
                    else if (zj == zRegion && ! isLabeled[j] && filled[j] > zj)
                    {
                        isLabeled[j] = 1;
                        stack.push_back(j);
                    }
                }
            }

            if (! hasLowerNeighbour)
            {
                pits.push_back({zRegion, pitCells.size(), region.size()});
                pitCells.insert(pitCells.end(), region.begin(), region.end());
            }
        }

        // lowest pits first
        std::sort(pits.begin(), pits.end(), [](const Pit& a, const Pit& b) { return a.z < b.z; });

        // ---------------------------------------------------------------------
        // 4. least-cost breaching on the states (cell, number of lowered cells)
        // ---------------------------------------------------------------------
        constexpr float LENGTH_COST = 0.001f;   // [m] per cell: the shortest among equal channels
        constexpr double MIN_DROP = 0.001;      // [m] per cell: minimum slope of a channel to the DEM edge

        struct SearchNode
        {
            size_t cell;
            int parent;                         // index in nodes, -1 = source
        };

        struct QueueEntry
        {
            float cost;
            int length;                         // number of lowered cells
            int node;                           // index in nodes

            bool operator>(const QueueEntry& other) const
            {
                return (cost != other.cost) ? (cost > other.cost) : (length > other.length);
            }
        };

        // per-search arrays: the search id avoids resetting them
        std::vector<uint8_t> isPitCell(nrCells, 0);
        std::vector<int> popSearch(nrCells, -1);
        std::vector<int> minPoppedLength(nrCells, 0);
        std::vector<int> pushSearch(nrCells, -1);
        std::vector<float> lastPushCost(nrCells, 0.f);
        std::vector<int> lastPushLength(nrCells, 0);

        std::vector<SearchNode> nodes;
        std::vector<size_t> path;

        const bool isElevationLimit = ! std::isnan(minElevation) && ! isEqual(minElevation, NODATA);

        for (int search = 0; search < int(pits.size()); ++search)
        {
            const Pit& pit = pits[search];
            const float zPit = pit.z;
            const size_t firstCell = pitCells[pit.first];

            // already drained by a previous channel (also inside unbreached depressions where filled > zPit)
            bool isAlreadyDrained = (filled[firstCell] <= zPit);
            for (size_t n = 0; n < pit.count && ! isAlreadyDrained; ++n)
            {
                const size_t c = pitCells[pit.first + n];
                if (elevation(c) < zPit)
                {
                    isAlreadyDrained = true;
                    break;
                }
                const int row = int(c / nrCols);
                const int col = int(c % nrCols);
                for (int k = 0; k < 8; ++k)
                {
                    const int nr = row + D8_DR[k];
                    const int nc = col + D8_DC[k];
                    if (isValid(nr, nc) && elevation(index(nr, nc)) < zPit)
                    {
                        isAlreadyDrained = true;
                        break;
                    }
                }
            }
            if (isAlreadyDrained)
            {
                ++nrBreached;
                continue;
            }

            // below the minimum elevation: left to the filling
            if (isElevationLimit && zPit < minElevation)
            {
                ++nrNotBreached;
                continue;
            }

            // current spill level of the pit
            const float spillPit = filled[firstCell];

            // target: DEM outlet, or lower cell that drains not higher than the pit
            // (a cell at the same level as the pit would give a flat channel)
            auto isTarget = [&](size_t i)
            {
                if (isPitCell[i])
                    return false;
                if (isOutlet[i])
                    return true;
                return elevation(i) < zPit && filled[i] <= spillPit;
            };

            nodes.clear();
            std::priority_queue<QueueEntry, std::vector<QueueEntry>, std::greater<QueueEntry>> queue;

            // sources: perimeter cells of the pit (the interior cells cannot give shorter paths)
            for (size_t n = 0; n < pit.count; ++n)
                isPitCell[pitCells[pit.first + n]] = 1;

            for (size_t n = 0; n < pit.count; ++n)
            {
                const size_t c = pitCells[pit.first + n];
                const int row = int(c / nrCols);
                const int col = int(c % nrCols);

                bool isPerimeter = (pit.count == 1);
                for (int k = 0; k < 8 && ! isPerimeter; ++k)
                {
                    const int nr = row + D8_DR[k];
                    const int nc = col + D8_DC[k];
                    if (isValid(nr, nc) && ! isPitCell[index(nr, nc)])
                        isPerimeter = true;
                }

                if (isPerimeter)
                {
                    pushSearch[c] = search;
                    lastPushCost[c] = 0.f;
                    lastPushLength[c] = 0;
                    queue.push({0.f, 0, int(nodes.size())});
                    nodes.push_back({c, -1});
                }
            }

            int targetNode = -1;
            while (! queue.empty())
            {
                const QueueEntry top = queue.top();
                queue.pop();
                const size_t i = nodes[top.node].cell;

                if (popSearch[i] == search && top.length >= minPoppedLength[i])
                    continue;

                popSearch[i] = search;
                minPoppedLength[i] = top.length;

                if (isTarget(i))
                {
                    targetNode = top.node;
                    break;
                }

                const int row = int(i / nrCols);
                const int col = int(i % nrCols);
                for (int k = 0; k < 8; ++k)
                {
                    const int nr = row + D8_DR[k];
                    const int nc = col + D8_DC[k];
                    if (! isValid(nr, nc))
                        continue;

                    const size_t j = index(nr, nc);
                    if (isPitCell[j])
                        continue;

                    const float zj = elevation(j);
                    const float lowering = zj - zPit;
                    const bool targetJ = isTarget(j);

                    // lower cell that does not drain: blind depression, not crossed
                    if (zj < zPit && ! targetJ)
                        continue;
                    if (lowering > maxBreachDepth)
                        continue;

                    // every non-target cell (zj >= zPit) and every outlet above zPit will be lowered
                    const int newLength = top.length + ((targetJ && zj <= zPit) ? 0 : 1);
                    if (newLength > maxBreachLength)
                        continue;
                    if (popSearch[j] == search && newLength >= minPoppedLength[j])
                        continue;

                    const float distance = (D8_DR[k] != 0 && D8_DC[k] != 0) ? float(SQRT2) : 1.f;
                    const float newCost = top.cost + (std::max(0.f, lowering) + LENGTH_COST) * distance;

                    if (pushSearch[j] == search && newCost >= lastPushCost[j] && newLength >= lastPushLength[j])
                        continue;

                    pushSearch[j] = search;
                    lastPushCost[j] = newCost;
                    lastPushLength[j] = newLength;

                    queue.push({newCost, newLength, int(nodes.size())});
                    nodes.push_back({j, top.node});
                }
            }

            for (size_t n = 0; n < pit.count; ++n)
                isPitCell[pitCells[pit.first + n]] = 0;

            if (targetNode < 0)
            {
                ++nrNotBreached;
                continue;
            }

            // channel: path[0] = pit perimeter cell, path[n] = target
            path.clear();
            for (int node = targetNode; node >= 0; node = nodes[node].parent)
                path.push_back(nodes[node].cell);
            std::reverse(path.begin(), path.end());

            const size_t n = path.size() - 1;
            const size_t target = path.back();

            // total drop of the channel: down to the target
            double totalDrop = std::max(0.0, double(zPit) - double(elevation(target)));
            // an outlet is lowered only when needed to give the channel a minimum slope
            const bool canLowerOutlet = isOutlet[target]
                                        && double(elevation(target)) > double(zPit) - MIN_DROP * double(n);
            if (canLowerOutlet)
            {
                const double outletFloor = std::max(double(originalElevation(target)) - double(maxBreachDepth),
                                                    double(zPit) - MIN_DROP * double(n));
                totalDrop = std::max(0.0, double(zPit) - std::min(double(elevation(target)), outletFloor));
            }

            // no cell lower than maxBreachDepth below the original DEM
            for (size_t k = 1; k < n; ++k)
            {
                const double allowedDrop = double(zPit) - (double(originalElevation(path[k])) - double(maxBreachDepth));
                totalDrop = std::min(totalDrop, std::max(0.0, allowedDrop) * double(n) / double(k));
            }

            // carve: monotonic profile from zPit to (zPit - totalDrop)
            if (canLowerOutlet)
            {
                const float minTargetZ = originalElevation(target) - maxBreachDepth;
                const float zTargetNew = std::max(minTargetZ, float(double(zPit) - totalDrop));
                elevation(target) = std::min(elevation(target), zTargetNew);
            }

            for (size_t k = 1; k < n; ++k)
            {
                const float minCellZ = originalElevation(path[k]) - maxBreachDepth;
                const float zk = std::max(minCellZ, float(double(zPit) - totalDrop * double(k) / double(n)));
                elevation(path[k]) = std::min(elevation(path[k]), zk);
            }

            // update the spill levels: the cells drained by the channel become valid targets
            for (size_t k = path.size(); k-- > 0;)
            {
                const size_t c = path[k];
                float newSpill = elevation(c);
                if (! isOutlet[c])
                {
                    const int row = int(c / nrCols);
                    const int col = int(c % nrCols);
                    float minNeighbourSpill = NO_SPILL;
                    for (int d = 0; d < 8; ++d)
                    {
                        const int nr = row + D8_DR[d];
                        const int nc = col + D8_DC[d];
                        if (isValid(nr, nc))
                            minNeighbourSpill = std::min(minNeighbourSpill, filled[index(nr, nc)]);
                    }
                    newSpill = std::max(newSpill, minNeighbourSpill);
                }

                if (newSpill < filled[c])
                {
                    filled[c] = newSpill;
                    openCells.push({newSpill, c});
                }
            }

            while (! openCells.empty())
            {
                const float spill = openCells.top().first;
                const size_t u = openCells.top().second;
                openCells.pop();
                if (spill > filled[u])
                    continue;

                const int row = int(u / nrCols);
                const int col = int(u % nrCols);
                for (int d = 0; d < 8; ++d)
                {
                    const int nr = row + D8_DR[d];
                    const int nc = col + D8_DC[d];
                    if (! isValid(nr, nc))
                        continue;

                    const size_t v = index(nr, nc);
                    const float newSpill = std::max(elevation(v), spill);
                    if (newSpill < filled[v])
                    {
                        filled[v] = newSpill;
                        openCells.push({newSpill, v});
                    }
                }
            }

            ++nrBreached;
        }

        updateMinMaxRasterGrid(&outputRaster);

        // ---------------------------------------------------------------------
        // 5. optional map of the modified cells: lowering [m]
        // ---------------------------------------------------------------------
        if (breachMap != nullptr)
        {
            if (! breachMap->initializeGrid(dem.header))
            {
                errorStr = "Memory error: breach map.";
                return false;
            }

            for (int row = 0; row < nrRows; ++row)
                for (int col = 0; col < nrCols; ++col)
                {
                    if (! isValidCell[index(row, col)])
                        continue;

                    const float lowering = dem.value[row][col] - outputRaster.value[row][col];
                    if (lowering > 0.f)
                        breachMap->value[row][col] = lowering;
                }

            updateMinMaxRasterGrid(breachMap);
        }

        return true;
    }

}  // end gis namespace
