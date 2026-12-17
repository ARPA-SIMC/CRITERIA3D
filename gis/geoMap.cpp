/*!
    \copyright 2016 Fausto Tomei, Gabriele Antolini,
    Alberto Pistocchi, Marco Bittelli, Antonio Volta, Laura Costantini

    This file is part of CRITERIA3D.
    CRITERIA3D has been developed under contract issued by ARPAE Emilia-Romagna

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

    contacts:
    ftomei@arpae.it
    gantolini@arpae.it
*/


#include "geoMap.h"
#include <utility>
#include <algorithm>
#include <climits>

namespace gis
{

    Crit3DRasterWindow::Crit3DRasterWindow(int row0, int col0, int row1, int col1)
    {
        if (row0 > row1)
            std::swap(row0, row1);

        if (col0 > col1)
            std::swap(col0, col1);

        v[0].row = row0;
        v[0].col = col0;
        v[1].row = row1;
        v[1].col = col1;
    }


    bool updateColorScale(Crit3DRasterGrid* myGrid, const Crit3DRasterWindow& myWindow)
    {
        return updateColorScale(myGrid, myWindow.v[0].row, myWindow.v[0].col, myWindow.v[1].row, myWindow.v[1].col);
    }

    bool getUtmWindow(const Crit3DLatLonHeader& latLonHeader, const Crit3DRasterHeader& utmHeader,
                      const Crit3DRasterWindow& latLonWindow, Crit3DRasterWindow* utmWindow, int utmZone)
    {
        if (utmWindow == nullptr)
            return false;

        // the four corner cells of the lat/lon window
        Crit3DRasterCell corners[4];
        corners[0] = latLonWindow.v[0];
        corners[1] = latLonWindow.v[1];
        corners[2].row = latLonWindow.v[0].row;   corners[2].col = latLonWindow.v[1].col;
        corners[3].row = latLonWindow.v[1].row;   corners[3].col = latLonWindow.v[0].col;

        int row0 = INT_MAX, row1 = INT_MIN, col0 = INT_MAX, col1 = INT_MIN;
        for (const Crit3DRasterCell& cell : corners)
        {
            Crit3DGeoPoint geoPoint;
            Crit3DUtmPoint utmPoint;
            Crit3DRasterCell utmCell;

            getLatLonFromRowCol(latLonHeader, cell, &geoPoint);
            getUtmFromLatLon(utmZone, geoPoint, &utmPoint);
            getRowColFromXY(utmHeader, utmPoint, &utmCell);

            row0 = std::min(row0, utmCell.row);   row1 = std::max(row1, utmCell.row);
            col0 = std::min(col0, utmCell.col);   col1 = std::max(col1, utmCell.col);
        }

        *utmWindow = Crit3DRasterWindow(row0, col0, row1, col1);

        // false if the window does not intersect the UTM grid
        return ! (row1 < 0 || row0 >= utmHeader.nrRows || col1 < 0 || col0 >= utmHeader.nrCols);
    }

}
