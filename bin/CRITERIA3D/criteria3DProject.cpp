/*!
    \copyright 2018 Fausto Tomei, Gabriele Antolini,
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


#include "commonConstants.h"
#include "basicMath.h"
#include "utilities.h"
#include "criteria3DProject.h"
#include "gis.h"
#include "meteo.h"
#include "color.h"
#include "statistics.h"
#include "project.h"
#include "project3D.h"
#include "soilFluxes3D.h"
#include "hydrall.h"
#include "physics.h"
#include "shell.h"

#include <iostream>
#include <QVector3D>
#include <cfloat>
#include <omp.h>


Crit3DProject::Crit3DProject() : Project3D()
{
    _saveOutputRaster = false;
    _saveDailyState = false;
    _saveEndOfRunState = false;
    _saveYearlyState = false;
    _saveMonthlyState = false;

    #if QT_VERSION >= QT_VERSION_CHECK(6, 10, 0)
        modelFirstTime.setTimeZone(QTimeZone::UTC);
        modelLastTime.setTimeZone(QTimeZone::UTC);
    #else
        modelFirstTime.setTimeSpec(Qt::UTC);
        modelLastTime.setTimeSpec(Qt::UTC);
    #endif
}


void Crit3DProject::clearCropMaps()
{
    laiMap.clear();
    degreeDaysMap.clear();
    dailyTminMap.clear();
    dailyTmaxMap.clear();

    isCropInitialized = false;
}

void Crit3DProject::clearHydrallMaps()
{
    mapLast30DaysTAvg.clear();

    isHydrallInitialized = false;
}

void Crit3DProject::clearRothCMaps()
{
    monthlyFAW.clear();

    rothCModel.maps.clear();

    isRothCInitialized = false;
}

bool Crit3DProject::initializeHydrall()
{
    if (! DEM.isLoaded)
    {
        errorString = ERROR_STR_MISSING_DEM;
        return false;
    }

    if (! treeCoverMap.isLoaded)
    {
        errorString = "Load a tree cover map in order to compute Hydrall model.";
        return false;
    }
    logInfo("Initialize hydrall model...");


    //TODO fare anche clear hydrall maps
    mapLast30DaysTAvg.initializeGrid(DEM);

    initializeHydrallConversionVector();

    for (int row = 0; row < DEM.header.nrRows; row++)
    {
        for (int col = 0; col < DEM.header.nrCols; col++)
        {
            float height = DEM.value[row][col];
            if (! isEqual(height, DEM.header.flag))
            {
                mapLast30DaysTAvg.value[row][col] = 15.f; // initialize to 15°C
            }
        }
    }

    isHydrallInitialized = true;

    return true;
}

bool Crit3DProject::initializeHydrallConversionVector()
{
    //inizializzare un vettore che rimandi ai valori dei parametri ecofisiologici per hydrall che attraverso gli indici della croplist

    //approccio alternativo sarebbe avere nelle tabelle tipo tableEcophysiologicalParameters un id che corrisponde all'indice letto da .flt di copertura forestaoe
    //si inizializza conversionTablVector in modo che all'indice letto da .flt corrisponda l'indice da utilizzare invece nella tabella tableEcophysiologicalParameters (e le altre)
    //a quel punto, quando viene letta la currentCrop dentro assignETreal, viene letta come foresta secondo la mappa di landUse, poi viene letto il valore della specifica foresta
    //e infine si aggiorna la crop in base all'indice letto grazie al conversiontablevector. TODO parlarne con Anto

    hydrallModel.conversionTableVector.resize(cropList.size(), NODATA);

    for (unsigned int i = 0; i < cropList.size(); i++)
    {
        for (unsigned int j = 0; j < hydrallModel.plant.tableEcophysiologicalParameters.size(); j++)
        {
            if (cropList[i].idCrop == hydrallModel.plant.tableEcophysiologicalParameters[j].name)
            {
                hydrallModel.conversionTableVector[i] = j;
            }
        }
    }

    return true;
}


bool Crit3DProject::initializeRothC()
{
    logInfo("Initializing RothC...");

    clearRothCMaps();

    rothCModel.initialize();
    rothCModel.maps.initialize(DEM);

    monthlyFAW.initializeGrid(DEM.header);

    if (! mapLast30DaysTAvg.isLoaded)
    {
        mapLast30DaysTAvg.initializeGrid(DEM.header);
        // initialize to 15°C
        mapLast30DaysTAvg.setConstantValueWithBase(15, DEM);
    }

    if (! processes.computeCrop)
    {
        dailyTminMap.initializeGrid(DEM.header);
        dailyTmaxMap.initializeGrid(DEM.header);
    }

    if (! soilIndexMap.isLoaded)
        if (! setSoilIndexMap())
            return false;

    // CONVERSION TABLE
    rothCModel.conversionTableVector.resize(cropList.size(), NODATA);

    for (unsigned int i = 0; i < cropList.size(); i++)
    {
        for (unsigned int j = 0; j < rothCModel.tableYield.size(); j++)
        {
            if (cropList[i].idCrop == rothCModel.tableYield[j].name)
            {
                rothCModel.conversionTableVector[i] = j;
            }
        }
    }

    // CLAY MAP
    for (int row = 0; row < DEM.header.nrRows; ++row)
    {
        for (int col = 0; col < DEM.header.nrCols; ++col)
        {
            if(isEqual(DEM.value[row][col], DEM.header.flag))
                continue;

            int soilIndex = int(soilIndexMap.value[row][col]);
            if (soilIndex == NODATA)
                continue;

            const double clay = getRothCClayContent(soilIndex);  // [%]
            rothCModel.maps.setClay(clay, row, col);
        }
    }

    return true;
}


bool Crit3DProject::initializeRothC_full()
{
    if (! initializeRothC())
        return false;

    for (int row = 0; row < DEM.header.nrRows; row ++)
    {
        for (int col = 0; col < DEM.header.nrCols; col++)
        {
            if(isEqual(DEM.value[row][col], DEM.header.flag))
                continue;

            rothCModel.maps.decomposablePlantMaterial->value[row][col] = rothCModel.getDPM();
            rothCModel.maps.resistantPlantMaterial->value[row][col] = rothCModel.getRPM();
            rothCModel.maps.humifiedOrganicMatter->value[row][col] = rothCModel.getHUM();
            rothCModel.maps.microbialBiomass->value[row][col] = rothCModel.getBIO();
            rothCModel.maps.inertOrganicMatter->value[row][col] = rothCModel.getIOM();
            rothCModel.maps.soilOrganicMatter->value[row][col] = rothCModel.getSOC();
        }
    }

    logInfo("Initializing soil carbon content...");

    if (! initializeRothC_fromClimate())
        return false;

    isRothCInitialized = true;

    return true;
}


// initializing soil carbon content using climate of temperature and BIC
bool Crit3DProject::initializeRothC_fromClimate()
{
    if (! loadRothCTempMaps() || ! loadRothCBICMaps())
        return false;

    for (int row = 0; row < DEM.header.nrRows; row ++)
    {
        for (int col = 0; col < DEM.header.nrCols; col++)
        {
            if(isEqual(DEM.value[row][col], DEM.header.flag))
                continue;

            if(isEqual(soilIndexMap.value[row][col], soilIndexMap.header.flag))
                continue;

            rothCModel.setClay(rothCModel.maps.getClay(row, col));
            rothCModel.setInputC(getRothCYield(row, col));

            rothCModel.setStateVariables(row, col);

            if (! rothCModel.initializeFromClimate(
                        rothCModel.maps.getAvgTempVector(row, col),
                        rothCModel.maps.getAvgBICVector(row, col)) )
                continue;

            rothCModel.storeStateVariables(row, col);
        }
    }

    return true;
}


double Crit3DProject::getRothCYield(int row, int col)
{
    int treeCoverIndex = getTreeCoverIndexRowCol(row,col);
    int managementIndex, forestIndex;

    if (treeCoverIndex != NODATA && treeCoverIndex > 9)
    {
        std::string indexString = std::to_string(treeCoverIndex);
        if (indexString.size() >= 2)
        {
            managementIndex = std::stoi(indexString.substr(indexString.size()-1, indexString.size()-1));
            forestIndex = (treeCoverIndex - managementIndex) / 10 - 1;

            if (forestIndex < int(rothCModel.conversionTableVector.size()))
                return rothCModel.tableYield[rothCModel.conversionTableVector[forestIndex]].carbon;
            else
                return NODATA;
        }
    }

    return 0.36; //Value for CROP taken from Soussana, 2004

}


bool Crit3DProject::loadRothCTempMaps()
{
    constexpr int nrMonths = 12;

    const QString folderName = QString::fromStdString(rothCModel.temperatureMapFolderName);

    if (folderName.isEmpty())
    {
        logError("[RothC model] Set climate directory before.");
        return false;
    }

    QDir myDir(folderName);
    if (! myDir.exists())
    {
        logError("Temperature map directory does not exist: " + folderName);
        return false;
    }

    myDir.setNameFilters(QStringList("*.flt"));
    QList<QString> fileList = myDir.entryList();

    if (fileList.size() != nrMonths)
    {
        logError("Average temperature maps load from directory "
                 + folderName + " failed.\n"
                 + "Insufficient number of files.");
        return false;
    }

    for (int i = 0; i < nrMonths; ++i)
    {
        const std::string fileNamePath = rothCModel.temperatureMapFolderName + "/" + fileList[i].toStdString();

        std::string errorStr;
        gis::Crit3DRasterGrid raster;
        if (! gis::openRaster(fileNamePath, &raster, gisSettings.utmZone, errorStr))
        {
            logError("Average temperature map load failed: "
                     + fileList[i] + "\n"
                     + QString::fromStdString(errorStr));
            return false;
        }

        gis::resampleGrid(raster, rothCModel.maps.avgTempMap[i], DEM.header, aggrPrevailing, 0);
    }

    logInfo("Average temperature maps loaded from directory: " + folderName);

    return true;
}


bool Crit3DProject::loadRothCBICMaps()
{
    constexpr int nrMonths = 12;

    const QString folderName = QString::fromStdString(rothCModel.BICMapFolderName);

    if (folderName.isEmpty())
    {
        logError("[RothC model] Set climate directory before.");
        return false;
    }

    QDir myDir(folderName);
    if (!myDir.exists())
    {
        logError("BIC map directory does not exist: " + folderName);
        return false;
    }

    myDir.setNameFilters({"*.flt"});
    myDir.setSorting(QDir::Name | QDir::IgnoreCase);

    const QStringList fileList = myDir.entryList();

    if (fileList.size() != nrMonths)
    {
        logError("Average BIC maps load from directory "
                 + folderName + " failed.\n"
                 + "Expected " + QString::number(nrMonths)
                 + " files, found " + QString::number(fileList.size()) + ".");
        return false;
    }

    for (int i = 0; i < nrMonths; ++i)
    {
        const std::string fileNamePath = rothCModel.BICMapFolderName + "/"
                                                + fileList[i].toStdString();
        std::string errorStr;
        gis::Crit3DRasterGrid raster;

        if (!gis::openRaster(fileNamePath, &raster, gisSettings.utmZone, errorStr))
        {
            logError("Average BIC map load failed: "
                     + fileList[i] + "\n"
                     + QString::fromStdString(errorStr));
            return false;
        }

        gis::resampleGrid(raster, rothCModel.maps.avgBICMap[i], DEM.header, aggrPrevailing,0);
    }

    logInfo("Average BIC maps loaded from directory: " + folderName);

    return true;
}


// avg clay content [%]
double Crit3DProject::getRothCClayContent(int soilIndex)
{
    if (soilList[soilIndex].totalDepth <= 0.0)
        return NODATA;

    const auto& horizonVector = soilList[soilIndex].horizon;

    if (horizonVector.empty())
        return NODATA;

    double clayContent = 0;
    for (size_t i = 0; i < horizonVector.size(); ++i)
    {
        const double thickness = horizonVector[i].lowerDepth - horizonVector[i].upperDepth;
        clayContent += horizonVector[i].texture.clay * thickness * horizonVector[i].getSoilFraction();
    }

    // avg clay content [%]
    return clayContent / soilList[soilIndex].totalDepth;
}


bool Crit3DProject::initializeCropMaps()
{
    if (! DEM.isLoaded)
    {
        errorString = ERROR_STR_MISSING_DEM;
        return false;
    }

    logInfo("Initialize crop...");

    // initialize LAI and degree days map to NODATA
    laiMap.initializeGrid(DEM.header);
    degreeDaysMap.initializeGrid(DEM.header);

    dailyTminMap.initializeGrid(DEM.header);
    dailyTmaxMap.initializeGrid(DEM.header);

    return true;
}


bool Crit3DProject::initializeCropWithClimateData()
{
    if (! processes.computeCrop)
        return false;

    if (! initializeCropMaps())
        return false;

    if (landUnitList.empty() || cropList.empty())
    {
        errorString = "missing crop db or land use map";
        return false;
    }

    QDate currentDate = getCurrentDate();

    #pragma omp parallel for if(isParallelComputing())
    for (int row = 0; row < DEM.header.nrRows; row++)
    {
        for (int col = 0; col < DEM.header.nrCols; col++)
        {
            float height = DEM.value[row][col];
            if (isEqual(height, DEM.header.flag))
                continue;

            int index = getLandUnitIndexRowCol(row, col);
            if (!isCrop(index))
                continue;

            double degreeDays = 0;
            int firstDoy = 1;
            int lastDoy = currentDate.dayOfYear();

            if (gisSettings.startLocation.latitude >= 0)
            {
                // Northern hemisphere
                firstDoy = 1;
            }
            else
            {
                // Southern hemisphere
                if (currentDate.dayOfYear() >= 182)
                {
                    firstDoy = 182;
                }
                else
                {
                    firstDoy = -183;
                }
            }

            // daily cycle
            for (int doy = firstDoy; doy <= lastDoy; doy++)
            {
                int currentDoy = doy;
                int currentYear = currentDate.year();
                if (currentDoy <= 0)
                {
                    currentYear--;
                    currentDoy += 365;
                }
                Crit3DDate myDate = getDateFromDoy(currentYear, currentDoy);

                float tmin = climateParameters.getClimateVar(dailyAirTemperatureMin, myDate.month,
                                                             height, quality->getReferenceHeight());
                float tmax = climateParameters.getClimateVar(dailyAirTemperatureMax, myDate.month,
                                                             height, quality->getReferenceHeight());

                double currentDD = cropList[index].getDailyDegreeIncrease(tmin, tmax, DD_SINGLE_SINE);
                if (!isEqual(currentDD, NODATA))
                {
                    degreeDays += currentDD;
                }
            }

            degreeDaysMap.value[row][col] = float(degreeDays);
            laiMap.value[row][col] = cropList[index].getSimpleLAI(degreeDays, gisSettings.startLocation.latitude,
                                                                      currentDate.dayOfYear());
        }
    }

    logInfo("LAI initialized with climate data - doy: " + QString::number(currentDate.dayOfYear()));
    isCropInitialized = true;

    return true;
}


bool Crit3DProject::initializeCropFromDegreeDays(gis::Crit3DRasterGrid &myDegreeMap)
{
    initializeCropMaps();

    if (! myDegreeMap.isLoaded)
    {
        errorString = "Wrong degree days map: crop cannot be initialized.";
        processes.setComputeCrop(false);
        return false;
    }

     if (! landUseMap.isLoaded || landUnitList.empty())
    {
        errorString = "Crop db or land use map is missing: crop cannot be initialized.";
        processes.setComputeCrop(false);
        return false;
    }

    int currentDoy = getCurrentDate().dayOfYear();

    #pragma omp parallel for if(isParallelComputing())
    for (int row = 0; row < DEM.header.nrRows; row++)
    {
        for (int col = 0; col < DEM.header.nrCols; col++)
        {
            float height = DEM.value[row][col];
            if(isEqual(height, DEM.header.flag))
                continue;

            // field unit list and crop list have the same index
            int index = getLandUnitIndexRowCol(row, col);
            if (! isCrop(index))
                continue;

            double x, y;
            gis::getUtmXYFromRowCol(DEM.header, row, col, &x, &y);
            float currentDegreeDay = gis::getValueFromXY(myDegreeMap, x, y);
            if (! isEqual(currentDegreeDay, myDegreeMap.header.flag))
            {
                degreeDaysMap.value[row][col] = currentDegreeDay;
                laiMap.value[row][col] = cropList[index].getSimpleLAI(degreeDaysMap.value[row][col],
                                                 gisSettings.startLocation.latitude, currentDoy);
            }
        }
    }

    logInfo("LAI initialized with degree days map.");
    isCropInitialized = true;
    return true;
}


// Sum of daily fractions of available water
// It is divided by the number of days at the end of the month [RothC model]
void Crit3DProject::dailyUpdateMonthlyFAW()
{
    if (! monthlyFAW.isLoaded)
        return;

    if (! isCriteria3DInitialized)
        return;

    const float flag = monthlyFAW.header.flag;

    #pragma omp parallel for if(isParallelComputing())
    for (int row = 0; row < monthlyFAW.header.nrRows; ++row)
    {
        for (int col = 0; col < monthlyFAW.header.nrCols; ++col)
        {
            const double fractionAW = getFractionAvailableWater(row, col);

            if (isEqual(fractionAW, NODATA))
                continue;

            float& monthlyValue = monthlyFAW.value[row][col];

            if (isEqual(monthlyValue, flag))
                monthlyValue = static_cast<float>(fractionAW);
            else
                monthlyValue += static_cast<float>(fractionAW);
        }
    }
}


void Crit3DProject::dailyUpdateCropMaps(const QDate &myDate)
{
    int firstDoy = 1;
    if (gisSettings.startLocation.latitude < 0)
    {
        // Southern hemisphere
        firstDoy = 182;
    }

    const int currentDoy = myDate.dayOfYear();

    // reset the crop at the beginning of the new year
    if (currentDoy == firstDoy)
    {
        logInfo("Reset crop...");

        laiMap.emptyGrid();
        degreeDaysMap.emptyGrid();
    }

    const float flag = DEM.header.flag;

    #pragma omp parallel for if(isParallelComputing())
    for (int row = 0; row < DEM.header.nrRows; ++row)
    {
        for (int col = 0; col < DEM.header.nrCols; ++col)
        {
            // is valid point
            float height = DEM.value[row][col];
            if (isEqual(height, flag))
                continue;

            // landUnit list and crop list have the same index
            int index = getLandUnitIndexRowCol(row, col);
            if(!isCrop(index))
                continue;

            const float tmin = dailyTminMap.value[row][col];
            const float tmax = dailyTmaxMap.value[row][col];

            if(isEqual(tmin, flag) || isEqual(tmax, flag))
                continue;

            double dailyDD = cropList[index].getDailyDegreeIncrease(tmin, tmax, DD_SINGLE_SINE);

            if (isEqual(dailyDD, NODATA))
                continue;

            if (isEqual(degreeDaysMap.value[row][col], flag))
            {
                degreeDaysMap.value[row][col] = static_cast<float>(dailyDD);
            }
            else
            {
                degreeDaysMap.value[row][col] += static_cast<float>(dailyDD);
            }

            laiMap.value[row][col] = cropList[index].getSimpleLAI(degreeDaysMap.value[row][col],
                                            gisSettings.startLocation.latitude, currentDoy);
        }
    }
}


bool Crit3DProject::updateHydrall(const QDate &myDate)
{
    //set daily variables like temp, co2
    if (myDate.dayOfYear() != 1)
        return true;

    for (int row = 0; row < indexMap.at(0).header.nrRows; row++)
    {
        for (int col = 0; col < indexMap.at(0).header.nrCols; col++)
        {
            int surfaceIndex = indexMap.at(0).value[row][col];
            if(surfaceIndex == indexMap.at(0).header.flag)
                continue;

            //se firstDayOfYear, scrivi le mappe (mensili?) di LAI, biomassa, etc TODO
            //TODO, togliere?
            std::string myError;
            if (! gis::writeEsriGrid(getCompleteFileName("treeNPP_"+myDate.toString("yyyyMMdd"), PATH_OUTPUT).toStdString(), hydrallMaps.treeNetPrimaryProduction, myError))
            {
                errorString = QString::fromStdString(myError);
                return false;
            }

            if (! gis::writeEsriGrid(getCompleteFileName("understoreyNPP_"+myDate.toString("yyyyMMdd"), PATH_OUTPUT).toStdString(), hydrallMaps.understoreyNetPrimaryProduction, myError))
            {
                errorString = QString::fromStdString(myError);
                return false;
            }

            //forest index
            int forestIndex = NODATA;
            int managementIndex = NODATA;
            const int treeCoverIndex = getTreeCoverIndexRowCol(row,col);

            if (treeCoverIndex != NODATA && treeCoverIndex > 9)
            {
                std::string indexString = std::to_string(treeCoverIndex);
                if (indexString.size() >= 2)
                {
                    managementIndex = std::stoi(indexString.substr(indexString.size()-1, indexString.size()-1));
                    forestIndex = (treeCoverIndex - managementIndex) / 10 - 1;
                }
            }

            if (forestIndex == NODATA || managementIndex == NODATA)
                return false;

            hydrallModel.setYear(myDate.year());
            hydrallModel.weatherVariable.setYearlyET0(hydrallMaps.yearlyET0->getValueFromRowCol(row, col));
            hydrallModel.weatherVariable.setYearlyPrec(hydrallMaps.yearlyPrec->getValueFromRowCol(row, col));

            hydrallModel.setStateVariables(hydrallMaps, row, col);
            hydrallModel.setPlantVariables(forestIndex, NODATA);

            hydrallModel.simplifiedGrowthStand(); // TODO quit this line - temporary position to prompt check
            hydrallMaps.outputC->value[row][col] = hydrallModel.getOutputC(); //o qualcosa del genere

            hydrallModel.resetStandVariables();
            hydrallMaps.treeNetPrimaryProduction->value[row][col] = 0;
            hydrallMaps.understoreyNetPrimaryProduction->value[row][col] = 0;
            hydrallMaps.yearlyPrec->value[row][col] = 0;
            hydrallMaps.yearlyET0->value[row][col] = 0;

            if (myDate.month() == hydrallModel.firstMonthVegetativeSeason) //TODO
            {
                /* in case of the first day of the year
                 * the algorithms devoted to allocate dry matter
                 * into the biomass pools (foliage, sapwood and fine roots)
                 */
                //hydrallModel.growthStand();
                //hydrallModel.resetStandVariables();
                //grtree
            }
        }
    }
    hydrallModel.isFirstYearSimulation = false;

    return true;
}


bool Crit3DProject::updateRothC(const QDate &myDate)
{
    // only first date of month
    if (myDate.day() != 1)
        return true;

    const float flag = DEM.header.flag;

    for (int row = 0; row < DEM.header.nrRows; row++)
    {
        for (int col = 0; col < DEM.header.nrCols; col++)
        {
            // check dtm and soil
            float height = DEM.value[row][col];
            if (isEqual(height, flag))
                continue;

            if (! setRothCVariables(row, col, myDate))
                continue;

            rothCModel.setStateVariables(row, col);

            if (rothCModel.checkCellPools())
                continue;

            // call RothC model
            rothCModel.RothC();

            rothCModel.storeStateVariables(row, col);

            // reset fraction of available water
            monthlyFAW.value[row][col] = 0;

            // reset C input
            rothCModel.setInputC(0.0);
        }
    }

    return true;
}


bool Crit3DProject::setRothCVariables(int row, int col, const QDate &myDate)
{
    // clay content [%]
    const double clay = rothCModel.maps.getClay(row, col);
    if (isEqual(clay, NODATA))
        return false;

    // average temperature [°C]
    const float avgT = mapLast30DaysTAvg.value[row][col];
    if (isEqual(avgT, mapLast30DaysTAvg.header.flag))
        return false;

    // cumulated fraction of available water [-]
    const float sumFAW = monthlyFAW.value[row][col];
    if (isEqual(sumFAW, monthlyFAW.header.flag))
        return false;

    // compute number of days of previous month
    int year =  myDate.year();
    int month = myDate.month()-1;
    if (month == 0)
    {
        month = 12;
        year--;
    }
    const int nrDays = getDaysInMonth(month, year);

    // fraction of available water [-]
    const double fractionAW = sumFAW / nrDays;

    // set variables
    rothCModel.setClay(clay);               // [%]
    rothCModel.setAvgTemperature(avgT);     // [°C]
    rothCModel.setFractionAW(fractionAW);   // [-]
    rothCModel.setPlantCover(1);            // understorey
    rothCModel.setSixMonthBIC(NODATA);      // use only in climate initializing

    // CARBON INPUT
    double inputCTable = NODATA;
    const double hydrallOutputC = hydrallMaps.outputC->value[row][col]; //o qualcosa del genere; controlla perché sembra leggere sempre lo stesso valore. è giusto?

    // yield table must be used when initialising rothC or for first year of simulation of hydrall+rothC
    // hydrall still hasn't produced its first carbon output
    if (! processes.computeHydrall || isEqual(hydrallOutputC, NODATA) || hydrallOutputC < EPSILON)
        inputCTable = getRothCYield(row, col);

    if (processes.computeHydrall && !isEqual(hydrallOutputC, NODATA) && hydrallOutputC > EPSILON)
    {
        // read from hydrall (eventually from crop too?). output used is from previous year and divided by 12 months
        rothCModel.setInputC(hydrallOutputC / 12.0); //TODO: ipotetica distribuzione diversa da questa
    }
    else if (!isEqual(inputCTable, NODATA))
    {
        rothCModel.setInputC(inputCTable / 12.0);
    }
    else
    {
        rothCModel.setInputC(NODATA);
    }

    return true;
}


/*!
 * \brief assignETreal
 * Assigns actual soil evaporation and crop transpiration over the whole domain.
 */
void Crit3DProject::assignETreal()
{
    double tmpTotalEvaporation = 0;               // [m3 h-1]
    double tmpTotalTranspiration = 0;             // [m3 h-1]
    const double area = DEM.header.cellSize * DEM.header.cellSize;  // [m2]

    Crit3DHydrall myHydrallModel = hydrallModel;
    const int nrRows = indexMap.at(0).header.nrRows;
    const int nrCols = indexMap.at(0).header.nrCols;
    const int flag = int(indexMap.at(0).header.flag);

    #pragma omp parallel for if(isParallelComputing()) firstprivate(myHydrallModel) reduction(+:tmpTotalEvaporation, tmpTotalTranspiration)
    for (int row = 0; row < nrRows; row++)
    {
        for (int col = 0; col < nrCols; col++)
        {
            const int surfaceIndex = indexMap.at(0).value[row][col];
            if (surfaceIndex == flag)
                continue;;

            const int soilIndex = getSoilIndex(row, col);

            float currentLAI = 0;          // Leaf Area Index [-]
            if (laiMap.isLoaded)
            {
                const float laiMapValue = laiMap.getValueFromRowCol(row, col);
                if (! isEqual(laiMapValue, laiMap.header.flag))
                    currentLAI = laiMapValue;
            }

            // assigns actual evaporation
            const double actualEvap = assignEvaporation(row, col, currentLAI, soilIndex);       // [mm h-1]
            const double evapFlow = area * (actualEvap / 1000.);                                // [m3 h-1]
            tmpTotalEvaporation += evapFlow;                                                    // [m3 h-1]

            // HYDRALL forest index
            int forestIndex = NODATA;
            if (processes.computeHydrall)
            {
                int managementIndex = NODATA;
                const int treeCoverIndex = getTreeCoverIndexRowCol(row,col);

                if (treeCoverIndex != NODATA && treeCoverIndex > 9)
                {
                    std::string indexString = std::to_string(treeCoverIndex);
                    if (indexString.size() >= 2)
                    {
                        managementIndex = std::stoi(indexString.substr(indexString.size()-1, indexString.size()-1));
                        forestIndex = (treeCoverIndex - managementIndex) / 10 - 1;
                    }
                }

                myHydrallModel.plant.management = managementIndex;
            }

            // TRANPIRATION
            const int cropIndex = getLandUnitIndexRowCol(row, col);
            if ((cropIndex != NODATA && (int)cropList.size() > cropIndex) || (forestIndex != NODATA && forestIndex >= 0))
            {
                Crit3DCrop currentCrop;
                if (forestIndex != NODATA  && forestIndex >= 0 && (int)cropList.size() > forestIndex)
                    currentCrop = cropList[forestIndex];
                else if (cropIndex != NODATA && (int)cropList.size() > cropIndex)
                    currentCrop = cropList[cropIndex];
                else
                    continue;

                // assigns actual transpiration
                if (currentLAI > 0)
                {
                    const float degreeDays = degreeDaysMap.value[row][col];

                    const double actualTransp = assignTranspiration(row, col, currentCrop, currentLAI, degreeDays);   // [mm h-1]
                    // TODO verificare che la traspirazione ottenuta da hydrall sia confrontabile e nel caso mettere un if che decida come computare la traspirazione

                    const double traspFlow = area * (actualTransp / 1000.);     // [m3 h-1] flux
                    tmpTotalTranspiration += traspFlow;                         // [m3 h-1] flux
                }

                if (processes.computeHydrall && forestIndex != NODATA)
                {
                    if (currentCrop.roots.rootDensity.empty())
                    {
                        // compute root lenght
                        float depth = 0;
                        if (soilIndex != NODATA)
                        {
                            depth = soilList[soilIndex].totalDepth; //clear strutture root density
                            currentCrop.computeRootLength3D(degreeDaysMap.value[row][col], depth);

                            // compute root density
                            root::computeRootDensity3D(currentCrop, soilList[soilIndex], nrLayers, layerDepth, layerThickness);
                        }
                    }

                    myHydrallModel.soil.setRootDensity(currentCrop.roots.rootDensity);
                    myHydrallModel.plant.setLAICanopy(std::max(0.f, currentLAI));
                    myHydrallModel.plant.setLAICanopyMin(currentCrop.LAImin);
                    myHydrallModel.plant.setLAICanopyMax(currentCrop.LAImax);

                    if (soilIndex != NODATA)
                        computeHydrallModel(myHydrallModel, row, col, forestIndex);
                }

                if (processes.computeRothC)
                {
                    // TODO FT non è corretto (trasformare in mappa)
                    //rothCModel.setPlantCover(currentLAI / currentCrop.LAImax);
                }
            }
        }
    }

    totalEvaporation = tmpTotalEvaporation;             // [m3 h-1]
    totalTranspiration = tmpTotalTranspiration;         // [m3 h-1]
}


void Crit3DProject::assignPrecipitation()
{
    // initialize
    totalPrecipitation = 0;                 // [m3]

    double area = DEM.header.cellSize * DEM.header.cellSize;

    gis::Crit3DRasterGrid *snowFallMap, *snowMeltMap;
    bool isSnow = false;
    if (processes.computeSnow)
    {
        snowFallMap = snowMaps.getSnowFallMap();
        snowMeltMap = snowMaps.getSnowMeltMap();
        isSnow = (snowFallMap != nullptr && snowMeltMap != nullptr);
    }

    // precipitation
    for (long row = 0; row < indexMap.at(0).header.nrRows; row++)
    {
        for (long col = 0; col < indexMap.at(0).header.nrCols; col++)
        {
            int surfaceIndex = indexMap.at(0).value[row][col];
            if (surfaceIndex == indexMap.at(0).header.flag)
                continue;

            float prec = hourlyMeteoMaps->mapHourlyPrec->value[row][col];
            if (isEqual(prec, hourlyMeteoMaps->mapHourlyPrec->header.flag))
                continue;

            float liquidWater = prec;
            if (isSnow)
            {
                float currentSnowFall = snowFallMap->value[row][col];
                float currentSnowMelt = snowMeltMap->value[row][col];
                if (! isEqual(currentSnowFall, snowFallMap->header.flag)
                    && ! isEqual(currentSnowMelt, snowMeltMap->header.flag))
                {
                    liquidWater = prec - currentSnowFall + currentSnowMelt;
                }
            }
            if (liquidWater > 0)
            {
                double flow = area * (liquidWater / 1000.);                         // [m3 h-1]
                totalPrecipitation += flow;                                         // [m3 h-1]

                float precSurfaceWater = computeSoilCracking(row, col, liquidWater);
                double surfaceFlow = area * (precSurfaceWater / 1000.);             // [m3 h-1]
                if ((surfaceFlow / 3600.) > 0.)
                {
                    waterSinkSource[surfaceIndex] += surfaceFlow / 3600.;           // [m3 s-1]
                }
            }
        }
    }
}


/*!
 * \brief computeSoilCracking
 * Preferential infiltration of precipitation into shrinkage cracks of dry clay soils.
 * Active only if the topsoil horizons (down to MAX_CRACKING_DEPTH) have clay >= MIN_CLAY_FRACTION
 * over a thickness >= MIN_FINE_LAYER_DEPTH, and the average relative dryness
 * (thetaFC - theta) / (thetaFC - thetaWP) exceeds MIN_DRYNESS. Wet bottom layers are excluded.
 * The infiltrated fraction grows linearly up to MAX_DRYNESS; layers are filled from the bottom up,
 * each up to its crack volume K_SHRINK * dryness * (thetaFC - thetaWP), adding the water to waterSinkSource
 * [m3 s-1] over an hourly time step. At least surfacePond always remains on the surface.
 * \param row, col          cell position
 * \param precipitation     hourly precipitation [mm]
 * \return residual surface water after infiltration into soil cracks [mm]
 */
float Crit3DProject::computeSoilCracking(int row, int col, float precipitation)
{
    const double MAX_CRACKING_DEPTH = 0.6;              // [m]
    const double MIN_FINE_LAYER_DEPTH = 0.2;            // [m]
    const double MIN_CLAY_FRACTION = 0.30;              // [-] clay content of the fine earth
    const double MIN_DRYNESS = 0.3;                     // [-] cracks start to open
    const double MAX_DRYNESS = 0.7;                     // [-] cracks fully open
    const double K_SHRINK = 0.5;                        // [-] crack volume per unit of water lost below FC (must be <= 1)

    // check soil
    const int soilIndex = getSoilIndex(row, col);
    if (soilIndex == NODATA)
        return precipitation;

    const soil::Crit3DSoil& soil = soilList[soilIndex];
    const long indexFlag = long(indexMap.at(0).header.flag);

    // check surface
    const long surfaceNodeIndex = indexMap.at(0).value[row][col];
    if (surfaceNodeIndex == indexFlag)
        return precipitation;

    // check pond [mm]
    const double minimumPond = getCriteria3DVar(surfacePond, surfaceNodeIndex);     // [mm]
    if (precipitation <= minimumPond)
        return precipitation;

    // check soil depth
    const double soilDepth = std::min(computationSoilDepth, soil.totalDepth);
    if (soilDepth < MIN_FINE_LAYER_DEPTH)
        return precipitation;

    // check clay content (contiguous horizons from the surface)
    double maxDepth = std::min(soilDepth, MAX_CRACKING_DEPTH);                     // [m]

    int lastClayHorizon = NODATA;
    for (int h = 0; h < soil.nrHorizons()
                    && soil.horizon[h].upperDepth < maxDepth; ++h)
    {
        if (soil.horizon[h].texture.clay / 100. < MIN_CLAY_FRACTION)
            break;

        lastClayHorizon = h;
    }

    if (lastClayHorizon == NODATA)
        return precipitation;

    maxDepth = std::min(soil.horizon[lastClayHorizon].lowerDepth, maxDepth);

    // clay horizon is too thin
    if (maxDepth < MIN_FINE_LAYER_DEPTH - EPSILON)
        return precipitation;

    // compute dryness and crack volume for each soil layer
    std::vector<double> crackVolumeList(nrLayers, 0.0);         // [m3 m-3]
    std::vector<double> drynessList(nrLayers, 0.0);             // [-]
    double crackDepth = 0.0;                                    // [m]
    double drynessSum = 0.0;                                    // [m]

    // start from first subsurface layer
    unsigned int layerIndex = 1;
    while (layerIndex < nrLayers && layerDepth[layerIndex] <= maxDepth)
    {
        const long nodeIndex = indexMap.at(layerIndex).value[row][col];
        if (nodeIndex == indexFlag)
            break;

        const int h = soil::getHorizonIndex(soil, layerDepth[layerIndex]);
        if (h == NODATA)
            break;

        const soil::Crit3DHorizon& horizon = soil.horizon[h];

        // bulk water content
        const double theta = getCriteria3DVar(volumetricWaterContent, nodeIndex);           // [m3 m-3]
        const double thetaFC = horizon.waterContentFC;                                      // [m3 m-3]
        const double thetaWP = horizon.waterContentWP;                                      // [m3 m-3]
        if (thetaFC <= thetaWP)
            break;

        // relative dryness: 0 = field capacity or wetter, 1 = wilting point or drier
        const double dryness = std::clamp((thetaFC - theta) / (thetaFC - thetaWP), 0.0, 1.0);

        // crack volume of the bulk
        crackVolumeList[layerIndex] = K_SHRINK * dryness * (thetaFC - thetaWP);             // [m3 m-3]
        drynessList[layerIndex] = dryness;

        drynessSum += dryness * layerThickness[layerIndex];
        crackDepth += layerThickness[layerIndex];
        ++layerIndex;
    }

    // excludes wet layers at the bottom of the crack
    int lastLayer = int(layerIndex) - 1;
    while (lastLayer > 0 && drynessList[lastLayer] < (MIN_DRYNESS * 0.5))
    {
        crackDepth -= layerThickness[lastLayer];
        drynessSum -= drynessList[lastLayer] * layerThickness[lastLayer];
        --lastLayer;
    }

    if (crackDepth < MIN_FINE_LAYER_DEPTH - EPSILON)
        return precipitation;

    const double avgDryness = drynessSum / crackDepth;                  // [-]
    if (avgDryness <= MIN_DRYNESS)
        return precipitation;

    // THERE IS A SOIL CRACK
    const double crackRatio = std::clamp((avgDryness - MIN_DRYNESS) /
                                         (MAX_DRYNESS - MIN_DRYNESS), 0.0, 1.0);

    const double maxInfiltration = precipitation * crackRatio;                              // [mm]
    const double surfaceWater = std::max(precipitation - maxInfiltration, minimumPond);     // [mm]
    const double potentialInfiltration = std::max(0.0, precipitation - surfaceWater);       // [mm]

    const double area = DEM.header.cellSize * DEM.header.cellSize;                          // [m2]

    double residualDownWater = potentialInfiltration;

    // filling from the bottom of crack
    for (int l = lastLayer; l > 0; --l)
    {
        if (residualDownWater <= 0)
            break;

        const long nodeIndex = indexMap.at(l).value[row][col];
        const double layerThick_mm = layerThickness[l] * 1000;          // [mm]

        double layerWater = layerThick_mm * crackVolumeList[l];         // [mm]
        layerWater = std::min(layerWater, residualDownWater);

        const double flow = area * (layerWater / 1000.);                // [m3]
        const double flowRate = flow / 3600.;                           // [m3 s-1]

        if (flowRate > 0.0)
        {
            waterSinkSource[nodeIndex] += flowRate;                     // [m3 s-1]
            residualDownWater -= layerWater;                            // [mm]
        }
    }

    // residual surface water [mm]
    return surfaceWater + residualDownWater;
}


bool Crit3DProject::startModels(const QDateTime &firstTime, const QDateTime &lastTime)
{
    if (! checkProcesses())
        return false;

    std::cout << "First time: " << firstTime.date().toString("yyyy-MM-dd").toStdString() << " H" << firstTime.time().hour() << std::endl;
    std::cout << "Last time: " << lastTime.date().toString("yyyy-MM-dd").toStdString() << " H" << lastTime.time().hour() << std::endl;

    if (lastTime < firstTime)
    {
        errorString = "Wrong Time: lastTime < firstTime";
        return false;
    }

    logInfoGUI("Loading meteo data...");
    bool loadHourly = true;
    bool isdataLoaded = loadMeteoPointsData(firstTime.date().addDays(-1), lastTime.date().addDays(+1), loadHourly, false, false);
    closeLogInfo();
    if (! isdataLoaded)
    {
        logError("No data available for this period.");
        return false;
    }

    // initialize
    modelFirstTime = firstTime;
    modelLastTime = lastTime;
    isModelPaused = false;
    isModelStopped = false;

    return runModels(firstTime, lastTime);
}


bool Crit3DProject::runModels(const QDateTime &firstTime, const QDateTime &lastTime, bool isRestart)
{
    if (! isRestart)
    {
        // create tables for output points
        if (isSaveOutputPoints())
        {
            if (! writeOutputPointsTables())
            {
                logError();
                return false;
            }
        }

        // initialize meteo maps
        if (processes.computeMeteo)
        {
            hourlyMeteoMaps->initialize();

            // load td maps if needed
            if (interpolationSettings.getUseTD())
            {
                logInfoGUI("Loading topographic distance maps...");
                if (! loadTopographicDistanceMaps(true, false))
                    return false;
            }
        }

        // initialize radiation maps
        if (processes.computeRadiation)
        {
            radiationMaps->initializeData();
        }

        logInfo("\nComputation start: " + QDateTime::currentDateTime().toString(Qt::ISODate));
        isModelRunning = true;
    }

    QDate firstDate = firstTime.date();
    QDate lastDate = lastTime.date();
    int hour1 = firstTime.time().hour();
    int hour2 = lastTime.time().hour();

    // cycle on days
    QString currentOutputPath;
    for (QDate myDate = firstDate; myDate <= lastDate; myDate = myDate.addDays(1))
    {
        setCurrentDate(myDate);

        if (processes.computeWater)
        {
            dailyUpdatePond();
        }

        if (processes.computeHydrall && myDate.dayOfYear() == 1)
        {
            updateHydrall(myDate);
        }

        if (processes.computeRothC && myDate.day() == 1)
        {
            updateRothC(myDate); //da mettere dopo hydrall altrimenti perdiamo il primo anno di hydrall
        }

        if (isSaveOutputRaster())
        {
            // create directory for hourly raster output
            currentOutputPath = getProjectPath() + PATH_OUTPUT + myDate.toString("yyyy/MM/dd/");
            if (!QDir().mkpath(currentOutputPath))
            {
                logError("Creation of directory for hourly raster output failed:" + currentOutputPath);
                setSaveOutputRaster(false);
            }
        }

        // cycle on hours
        int firstHour = (myDate == firstDate) ? hour1 : 0;
        int lastHour = (myDate == lastDate) ? hour2 : 23;

        for (int hour = firstHour; hour <= lastHour; hour++)
        {
            setCurrentHour(hour);
            if (currentSeconds == 0 || currentSeconds == 3600)
                isRestart = false;

            if (! runModelHour(currentOutputPath, isRestart))
            {
                isModelRunning = false;
                logError();
                return false;
            }

            // update daily temperature maps from hourly
            if (processes.computeCrop || processes.computeHydrall || processes.computeRothC)
            {
                if (! updateDailyTemperatures())
                {
                    logError();
                    return false;
                }
            }

            // Hydrall maps update must be done hourly, otherwise ETReal data are not stored
            if (processes.computeHydrall)
            {
                if (! updateHydrallYearlyMaps())
                {
                    logError();
                    return false;
                }
            }

            // output points
            if (isSaveOutputPoints() && currentSeconds == 3600)
            {
                logInfo("Write output points data...");
                if (! writeOutputPointsData())
                {
                    isModelRunning = false;
                    logError();
                    return false;
                }
            }

            if (isModelPaused || isModelStopped)
            {
                return true;
            }
        }

        if (processes.computeCrop || processes.computeHydrall || processes.computeRothC)
        {
            if (processes.computeCrop)
                dailyUpdateCropMaps(myDate);

            if (processes.computeRothC)
                dailyUpdateMonthlyFAW();

            if (processes.computeHydrall || processes.computeRothC)
                dailyUpdate30DaysTavg();

            // cleans daily temperature maps
            dailyTminMap.emptyGrid();
            dailyTmaxMap.emptyGrid();
        }

        if (modality == MODE_GUI)
            emit updateOutputSignal();

        if (isSaveDailyState() || (isSaveYearlyState() && myDate.dayOfYear() == 1) || (isSaveMonthlyState() && myDate.day() == 1))
        {
            QString dirName;
            saveModelsState(dirName);
        }
    }

    if (getCurrentTime() == modelLastTime)
    {
        if (isSaveEndOfRunState())
        {
            QString dirName;
            saveModelsState(dirName);
        }

        logInfo("\nComputation end: " + QDateTime::currentDateTime().toString(Qt::ISODate));
    }

    isModelRunning = false;

    return true;
}


bool Crit3DProject::updateHydrallYearlyMaps()
{
    if (! processes.computeHydrall)
        return true;

    if (hourlyMeteoMaps == nullptr
            || hourlyMeteoMaps->mapHourlyET0 == nullptr
            || hourlyMeteoMaps->mapHourlyPrec == nullptr)
    {
        errorString = "Missing hourly ET0 or precipitation maps";
        return false;
    }

    if (hydrallMaps.yearlyET0 == nullptr || hydrallMaps.yearlyPrec == nullptr)
    {
        errorString = "Missing yearly maps for Hydrall";
        return false;
    }

    if (! hydrallMaps.yearlyET0->isLoaded || ! hydrallMaps.yearlyPrec->isLoaded)
    {
        errorString = "Missing yearly maps for Hydrall";
        return false;
    }

    const int nrRows = DEM.header.nrRows;
    const int nrCols = DEM.header.nrCols;
    const float flag = DEM.header.flag;

    #pragma omp parallel for if(isParallelComputing())
    for (int row = 0; row < nrRows; row++)
    {
        for (int col = 0; col < nrCols; col++)
        {
            const float hourlyEt0 = hourlyMeteoMaps->mapHourlyET0->value[row][col];
            const float hourlyPrec = hourlyMeteoMaps->mapHourlyPrec->value[row][col];

            if (! isEqual(hourlyEt0, flag))
            {
                if (isEqual(hydrallMaps.yearlyET0->value[row][col], flag))
                    hydrallMaps.yearlyET0->value[row][col] = hourlyEt0;
                else
                    hydrallMaps.yearlyET0->value[row][col] += hourlyEt0;
            }

            if (! isEqual(hourlyPrec, flag))
            {
                if (isEqual(hydrallMaps.yearlyPrec->value[row][col], flag))
                    hydrallMaps.yearlyPrec->value[row][col] = hourlyPrec;
                else
                    hydrallMaps.yearlyPrec->value[row][col] += hourlyPrec;
            }
        }
    }

    return true;
}


// true if at least one output point is active
bool Crit3DProject::isSaveOutputPoints() const
{
    if (currentDbOutputFileName.isEmpty() || outputPoints.empty())
        return false;

    for (const auto& point : outputPoints)
    {
        if (point.active)
            return true;
    }

    return false;
}


bool Crit3DProject::loadCriteria3DProject(const QString &fileName)
{
    if (fileName.isEmpty())
        return false;

    clear3DProject();
    initializeProject3D();

    if (! loadProjectSettings(fileName))
        return false;

    if (! loadProject3DSettings())
        return false;

    if (! loadProject())
    {
        if (errorType != ERROR_DBGRID && errorType != ERROR_OUTPUTPOINTLIST)
            return false;
    }

    if (! loadCriteria3DParameters())
        return false;

    //TODO: integrate with a specific flag in the UI and/or a specific shell command
    //soilFluxes3D::initializeLog(getFilePath(getCompleteFileName(logFileName, PATH_LOG)).toStdString(), getProjectName().toStdString());

    if (meteoPointsLoaded)
    {
        logInfoGUI("Check meteopoints first date...");
        meteoPointsDbFirstTime = findDbPointFirstTime();
    }

    // soil map and data
    if (soilMapFileName != "")
    {
        logInfoGUI("Load soil map...");
        loadSoilMap(soilMapFileName);
    }

    if (soilDbFileName != "")
        loadSoilDatabase(soilDbFileName);

    // land use map, crop data and tree cover map
    if (landUseMapFileName != "")
    {
        logInfoGUI("Load landuse map...");
        loadLandUseMap(landUseMapFileName);
    }

    if (! cropDbFileName.isEmpty())
        loadCropDatabase(cropDbFileName);

    if (! treeCoverMapFileName.isEmpty())
        loadTreeCoverMap(treeCoverMapFileName);

    if (! currentDbOutputFileName.isEmpty())
        loadOutputPointsDB(currentDbOutputFileName);

    QString projectName = getProjectName();
    if (projectName != "" && projectName != "default")
    {
        logInfo("Project " + projectName + " loaded");
    }

    closeLogInfo();

    setProjectLoaded(true);
    return true;
}


bool Crit3DProject::loadCriteria3DParameters()
{
    if (! loadProject3DParameters())
        return false;

    Q_FOREACH (QString group, parametersSettings->childGroups())
    {
        if (group == "RothC")
        {
            parametersSettings->beginGroup(group);

            if (parametersSettings->contains("BICMapsPath") && !parametersSettings->value("BICMapsPath").toString().isEmpty())
                rothCModel.BICMapFolderName = parametersSettings->value("BICMapsPath").toString().toStdString();

            if (parametersSettings->contains("temperatureMapsPath") && !parametersSettings->value("temperatureMapsPath").toString().isEmpty())
                rothCModel.temperatureMapFolderName = parametersSettings->value("temperatureMapsPath").toString().toStdString();

            parametersSettings->endGroup();
        }

        if (group == "snow")
        {
            parametersSettings->beginGroup(group);
            if (parametersSettings->contains("tempMaxWithSnow") && !parametersSettings->value("tempMaxWithSnow").toString().isEmpty())
            {
                snowModel.snowParameters.tempMaxWithSnow = parametersSettings->value("tempMaxWithSnow").toDouble();
            }
            if (parametersSettings->contains("tempMinWithRain") && !parametersSettings->value("tempMinWithRain").toString().isEmpty())
            {
                snowModel.snowParameters.tempMinWithRain = parametersSettings->value("tempMinWithRain").toDouble();
            }
            if (parametersSettings->contains("snowWaterHoldingCapacity") && !parametersSettings->value("snowWaterHoldingCapacity").toString().isEmpty())
            {
                snowModel.snowParameters.snowWaterHoldingCapacity = parametersSettings->value("snowWaterHoldingCapacity").toDouble();
            }
            if (parametersSettings->contains("skinThickness") && !parametersSettings->value("skinThickness").toString().isEmpty())
            {
                snowModel.snowParameters.skinThickness = parametersSettings->value("skinThickness").toDouble();
            }
            if (parametersSettings->contains("snowVegetationHeight") && !parametersSettings->value("snowVegetationHeight").toString().isEmpty())
            {
                snowModel.snowParameters.snowVegetationHeight = parametersSettings->value("snowVegetationHeight").toDouble();
            }
            if (parametersSettings->contains("soilAlbedo") && !parametersSettings->value("soilAlbedo").toString().isEmpty())
            {
                snowModel.snowParameters.soilAlbedo = parametersSettings->value("soilAlbedo").toDouble();
            }
            if (parametersSettings->contains("snowSurfaceDampingDepth") && !parametersSettings->value("snowSurfaceDampingDepth").toString().isEmpty())
            {
                snowModel.snowParameters.snowSurfaceDampingDepth = parametersSettings->value("snowSurfaceDampingDepth").toDouble();
            }
            parametersSettings->endGroup();
        }
    }

    return true;
}


bool Crit3DProject::writeCriteria3DParameters(bool isSnow, bool isWater)
{
    QString fileName = getCompleteFileName(parametersFileName, PATH_SETTINGS);
    if (! QFile(fileName).exists() || ! QFileInfo(fileName).isFile())
    {
        logError("Missing parametersSettings file: " + fileName);
        return false;
    }
    if (parametersSettings == nullptr)
    {
        logError("parametersSettings is null");
        return false;
    }

    if (isSnow)
    {
        parametersSettings->setValue("snow/tempMaxWithSnow", snowModel.snowParameters.tempMaxWithSnow);
        parametersSettings->setValue("snow/tempMinWithRain", snowModel.snowParameters.tempMinWithRain);
        parametersSettings->setValue("snow/snowWaterHoldingCapacity", snowModel.snowParameters.snowWaterHoldingCapacity);
        parametersSettings->setValue("snow/skinThickness", snowModel.snowParameters.skinThickness);
        parametersSettings->setValue("snow/snowVegetationHeight", snowModel.snowParameters.snowVegetationHeight);
        parametersSettings->setValue("snow/soilAlbedo", snowModel.snowParameters.soilAlbedo);
        parametersSettings->setValue("snow/snowSurfaceDampingDepth", snowModel.snowParameters.snowSurfaceDampingDepth);
    }

    if (isWater)
    {
        parametersSettings->setValue("soilWaterFluxes/isInitialWaterPotential", waterFluxesParameters.isInitialWaterPotential);
        parametersSettings->setValue("soilWaterFluxes/initialWaterPotential", waterFluxesParameters.initialWaterPotential);
        parametersSettings->setValue("soilWaterFluxes/initialDegreeOfSaturation", waterFluxesParameters.initialDegreeOfSaturation);

        parametersSettings->setValue("soilWaterFluxes/computeOnlySurface", waterFluxesParameters.computeOnlySurface);
        parametersSettings->setValue("soilWaterFluxes/computeAllSoilDepth", waterFluxesParameters.computeAllSoilDepth);
        parametersSettings->setValue("soilWaterFluxes/imposedComputationDepth", waterFluxesParameters.imposedComputationDepth);

        parametersSettings->setValue("soilWaterFluxes/conductivityHorizVertRatio", waterFluxesParameters.conductivityHorizVertRatio);

        parametersSettings->setValue("soilWaterFluxes/freeCatchmentRunoff", waterFluxesParameters.freeCatchmentRunoff);
        parametersSettings->setValue("soilWaterFluxes/freeBottomDrainage", waterFluxesParameters.freeBottomDrainage);
        parametersSettings->setValue("soilWaterFluxes/freeLateralDrainage", waterFluxesParameters.freeLateralDrainage);

        parametersSettings->setValue("soilWaterFluxes/modelAccuracy", waterFluxesParameters.modelAccuracy);
        parametersSettings->setValue("soilWaterFluxes/numberOfThreads", waterFluxesParameters.numberOfThreads);
        parametersSettings->setValue("soilWaterFluxes/useLineal", waterFluxesParameters.useLineal);
        parametersSettings->setValue("soilWaterFluxes/linealmethod", waterFluxesParameters.linealMethod);

        // TODO parametri soil crack
        // parametersSettings->setValue("soilCracking/ ", );
    }

    parametersSettings->sync();

    return true;
}


bool Crit3DProject::check3DProject()
{
    if (!DEM.isLoaded || !meteoPointsLoaded)
    {
        if (! DEM.isLoaded)
            errorString = ERROR_STR_MISSING_DEM;
        else if (! meteoPointsLoaded)
            errorString = ERROR_STR_MISSING_DB;
        return false;
    }

    return true;
}


double Crit3DProject::getSoilVar(int soilIndex, int layerIndex, soil::soilVariable myVar)
{
    unsigned int hIndex = soilList[unsigned(soilIndex)].getHorizonIndex(layerDepth[unsigned(layerIndex)]);

    if (myVar == soil::soilWaterPotentialWP)
        return soilList[unsigned(soilIndex)].horizon[hIndex].wiltingPoint;
    else if (myVar == soil::soilWaterPotentialFC)
        return soilList[unsigned(soilIndex)].horizon[hIndex].fieldCapacity;
    else if (myVar == soil::soilWaterContentSat)
        return soilList[unsigned(soilIndex)].horizon[hIndex].waterContentSAT;
    else if (myVar == soil::soilWaterContentFC)
        return soilList[unsigned(soilIndex)].horizon[hIndex].waterContentFC;
    else if (myVar == soil::soilWaterContentWP)
        return soilList[unsigned(soilIndex)].horizon[hIndex].waterContentWP;
    else
        return NODATA;
}


void Crit3DProject::clear3DProject()
{
    snowMaps.clear();
    snowModel.initializeSnow();

    dailyTminMap.clear();
    dailyTmaxMap.clear();

    degreeDaysMap.clear();

    monthlyFAW.clear();
    mapLast30DaysTAvg.clear();

    rothCModel.maps.clear();
    hydrallMaps.clear();

    clearGlGeometry();

    clearProject3D();
}


bool Crit3DProject::computeAllMeteoMaps(const QDateTime& myTime, bool showInfo)
{
    if (! this->DEM.isLoaded)
    {
        errorString = "Load a Digital Elevation Model (DEM) before.";
        return false;
    }
    if (this->hourlyMeteoMaps == nullptr)
    {
        errorString = "Meteo maps not initialized.";
        return false;
    }

    this->hourlyMeteoMaps->setComputed(false);

    if (showInfo)
    {
        setProgressBar("Computing air temperature...", 6);
    }

    if (! interpolateHourlyMeteoVar(airTemperature, myTime))
        return false;

    if (showInfo)
    {
        updateProgressBarText("Computing air relative humidity...");
        updateProgressBar(1);
    }

    if (! interpolateHourlyMeteoVar(airRelHumidity, myTime))
        return false;

    if (showInfo)
    {
        updateProgressBarText("Computing precipitation...");
        updateProgressBar(2);
    }

    if (! interpolateHourlyMeteoVar(precipitation, myTime))
        return false;

    if (showInfo)
    {
        updateProgressBarText("Computing wind intensity...");
        updateProgressBar(3);
    }

    if (! interpolateHourlyMeteoVar(windScalarIntensity, myTime))
        return false;

    if (showInfo)
    {
        updateProgressBarText("Computing global irradiance...");
        updateProgressBar(4);
    }

    if (! interpolateHourlyMeteoVar(globalIrradiance, myTime))
        return false;

    if (showInfo)
    {
        updateProgressBarText("Computing ET0...");
        updateProgressBar(5);
    }

    if (! this->hourlyMeteoMaps->computeET0PMMap(this->DEM, this->radiationMaps))
        return false;

    if (showInfo) closeProgressBar();

    this->hourlyMeteoMaps->setComputed(true);

    return true;
}


void Crit3DProject::setAllHourlyMeteoMapsComputed(bool value)
{
    if (radiationMaps != nullptr)
        radiationMaps->setComputed(value);

    if (hourlyMeteoMaps != nullptr)
        hourlyMeteoMaps->setComputed(value);
}


bool Crit3DProject::saveDailyOutput(QDate myDate, const QString& hourlyPath)
{
    QString dailyPath = getProjectPath() + "OUTPUT/daily/" + myDate.toString("yyyy/MM/dd/");
    QDir myDir;

    if (! myDir.mkpath(dailyPath))
    {
        logError("Creation daily output directory failed." );
        return false;
    }

    logInfo("Aggregate daily meteo data");
    Crit3DDate crit3DDate = getCrit3DDate(myDate);

    aggregateAndSaveDailyMap(airTemperature, aggrMin, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(airTemperature, aggrMax, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(airTemperature, aggrAverage, crit3DDate, dailyPath,hourlyPath);
    aggregateAndSaveDailyMap(precipitation, aggrSum, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(referenceEvapotranspiration, aggrSum, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(airRelHumidity, aggrMin, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(airRelHumidity, aggrMax, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(airRelHumidity, aggrAverage, crit3DDate, dailyPath, hourlyPath);
    aggregateAndSaveDailyMap(globalIrradiance, aggrSum, crit3DDate, dailyPath, hourlyPath);

    removeDirectory(hourlyPath);

    // save crop output

    // save water balance output

    return true;
}


bool Crit3DProject::initializeSnowModel()
{
    if (! DEM.isLoaded)
    {
        errorString = ERROR_STR_MISSING_DEM;
        return false;
    }

    snowMaps.initializeSnowMaps(DEM, snowModel.snowParameters.skinThickness);
    isSnowInitialized = true;

    return true;
}


void Crit3DProject::computeSnowPoint(Crit3DSnow &snowPoint, int row, int col)
{
    snowMaps.setPoint(snowPoint, row, col);

    const double airT = hourlyMeteoMaps->mapHourlyTair->value[row][col];
    const double prec = hourlyMeteoMaps->mapHourlyPrec->value[row][col];
    const double relHum = hourlyMeteoMaps->mapHourlyRelHum->value[row][col];
    const double windInt = hourlyMeteoMaps->mapHourlyWindScalarInt->value[row][col];
    const double globalRad = radiationMaps->globalRadiationMap->value[row][col];
    const double beamRad = radiationMaps->beamRadiationMap->value[row][col];
    const double transmissivity = radiationMaps->transmissivityMap->value[row][col];
    const double clearSkyTrans = radSettings.getClearSky();
    const double waterInFlow = 0;                               // TODO [mm]

    snowPoint.setSnowInputData(airT, prec, relHum, windInt, globalRad, beamRad, transmissivity, clearSkyTrans, waterInFlow);

    snowPoint.computeSnowBrooksModel();

    snowMaps.updateMapRowCol(snowPoint, row, col);
}


// it assumes that header of meteo and snow maps = header of DEM
bool Crit3DProject::computeSnowModel()
{
    // check
    if (! snowMaps.isInitialized)
    {
        logError("Initialize snow model before.");
        return false;
    }

    if (! hourlyMeteoMaps->getComputed())
    {
        logError("Missing meteo maps.");
        return false;
    }

    if (! radiationMaps->getComputed())
    {
        logError("Missing radiation map.");
        return false;
    }

    if (getComputeOnlyPoints())
    {
        for (unsigned int i = 0; i < outputPoints.size(); i++)
        {
            if (!outputPoints[i].active)
                continue;

            double x = outputPoints[i].utm.x;
            double y = outputPoints[i].utm.y;

            int row, col;
            DEM.getRowCol(x, y, row, col);
            if (! gis::isOutOfGridRowCol(row, col, DEM))
            {
                computeSnowPoint(snowModel, row, col);
            }
        }
    }
    else
    {
        Crit3DSnow snowPoint = snowModel;

        #pragma omp parallel for if (isParallelComputing()) firstprivate(snowPoint)
        for (int row = 0; row < DEM.header.nrRows; row++)
        {
            for (int col = 0; col < DEM.header.nrCols; col++)
            {
                if (! isEqual(DEM.value[row][col], DEM.header.flag))
                {
                    computeSnowPoint(snowPoint, row, col);
                }
                else
                {
                    snowMaps.flagMapRowCol(row, col);
                }
            }
        }

        snowMaps.updateRangeMaps();
    }

    return true;
}


bool Crit3DProject::computeHydrallModel(Crit3DHydrall &myHydrallModel, int row, int col, int forestIndex)
{
    // check
    if (! hourlyMeteoMaps->getComputed())
    {
        logError("Missing meteo maps.");
        return false;
    }
    if (! radiationMaps->getComputed())
    {
        logError("Missing radiation map.");
        return false;
    }
    if (! isCriteria3DInitialized)
    {
        logError("initialize soil fluxes before.");
        return false;
    }

    // set all necessary input variables
    if (! setHydrallVariables(myHydrallModel, row, col, forestIndex))
    {
        logError();
        return false;
    }

    // read state variables from corresponding state maps
    myHydrallModel.setStateVariables(hydrallMaps, row, col);

    // compute
    myHydrallModel.computeHydrallPoint();

    // check and save data
    // TODO CHECK NODATA
    myHydrallModel.saveStateVariables(hydrallMaps, row, col);

    // TODO clean
    //myHydrallModel.getPlantAndSoilVariables(hydrallMaps, row, col);

    return true;
}


bool Crit3DProject::setHydrallVariables(Crit3DHydrall &myHydrallModel, int row, int col, int forestIndex)
{
    //hourly variables
    myHydrallModel.setHourlyVariables(double(hourlyMeteoMaps->mapHourlyTair->value[row][col]), double(radiationMaps->globalRadiationMap->value[row][col]),
                                    double(hourlyMeteoMaps->mapHourlyPrec->value[row][col]), double(hourlyMeteoMaps->mapHourlyRelHum->value[row][col]),
                                    double(hourlyMeteoMaps->mapHourlyWindScalarInt->value[row][col]), double(radiationMaps->beamRadiationMap->value[row][col]),
                                    double(radiationMaps->diffuseRadiationMap->value[row][col]),
                                    double(radiationMaps->transmissivityMap->value[row][col] / CLEAR_SKY_TRANSMISSIVITY_DEFAULT),
                                    pressureFromAltitude(double(hourlyMeteoMaps->mapHourlyTair->value[row][col]), DEM.value[row][col]),
                                    getCrit3DDate(getCurrentDate()),double(radiationMaps->sunElevationMap->value[row][col]),
                                    mapLast30DaysTAvg.value[row][col],double(hourlyMeteoMaps->mapHourlyET0->value[row][col]));

    //TODO: plant height map
    hydrallMaps.plantHeight->value[row][col] = 10;   // [m]

    if (! myHydrallModel.setPlantVariables(forestIndex, hydrallMaps.plantHeight->value[row][col]))
    {
        errorString = "Wrong forest index in hydrall model.";
        return false;
    }

    // check soil
    int soilIndex = int(soilIndexMap.value[row][col]);
    if (soilIndex != NODATA)
    {
        //TODO

		// the condition on this for cycle includes the check of existance of the layers
		for (unsigned int i = 0; ((i < nrLayers) && (soilList[soilIndex].getHorizonIndex(layerDepth[i]))!= NODATA); i++)
		{
            myHydrallModel.setSoilVariables(i, indexMap.at(i).value[row][col], indexMap.at(i).header.flag,
                                          soilFluxes3D::getNodeWaterContent(indexMap.at(i).value[row][col]),
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].waterContentFC,
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].waterContentWP,
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].texture.clay,
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].texture.sand,
										  fabs(soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].lowerDepth-soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].upperDepth),
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].bulkDensity,
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].waterContentSAT,
										  soilList[soilIndex].horizon[soilList[soilIndex].getHorizonIndex(layerDepth[i])].waterConductivity.kSat,
                                          soilFluxes3D::getNodeMatricPotential(indexMap.at(i).value[row][col]));
		}
	}
    return true;
}


void Crit3DProject::dailyUpdate30DaysTavg()
{
    if (! dailyTminMap.isLoaded || ! dailyTmaxMap.isLoaded
        || ! mapLast30DaysTAvg.isLoaded)
        return;

    const float flag = DEM.header.flag;

    #pragma omp parallel for if (isParallelComputing())
    for (long row = 0; row < dailyTminMap.header.nrRows; ++row)
    {
        for (long col = 0; col < dailyTminMap.header.nrCols; ++col)
        {
            const float tmin = dailyTminMap.value[row][col];
            const float tmax = dailyTmaxMap.value[row][col];

            if (! isEqual(tmin, flag) && ! isEqual(tmax, flag))
            {
                const float tavg = (tmin + tmax) * 0.5;
                const float previousTavg = mapLast30DaysTAvg.value[row][col];
                if (isEqual(previousTavg, flag))
                    mapLast30DaysTAvg.value[row][col] = tavg;
                else
                {
                    // media mobile approssimata
                    mapLast30DaysTAvg.value[row][col] = (previousTavg * 29.0 + tavg) / 30.0;
                }
            }
        }
    }
}


bool Crit3DProject::updateDailyTemperatures()
{
    if (! dailyTminMap.isLoaded || ! dailyTmaxMap.isLoaded || ! hourlyMeteoMaps->mapHourlyTair->isLoaded)
        return false;

    const float flag = hourlyMeteoMaps->mapHourlyTair->header.flag;

    #pragma omp parallel for if (isParallelComputing())
    for (long row = 0; row < dailyTminMap.header.nrRows; ++row)
    {
        for (long col = 0; col < dailyTminMap.header.nrCols; ++col)
        {
            float airT = hourlyMeteoMaps->mapHourlyTair->value[row][col];

            if (isEqual(airT, flag))
                continue;

            float currentTmin = dailyTminMap.value[row][col];
            dailyTminMap.value[row][col] = isEqual(currentTmin, flag) ? airT : std::min(currentTmin, airT);

            float currentTmax = dailyTmaxMap.value[row][col];
            dailyTmaxMap.value[row][col] = isEqual(currentTmax, flag) ? airT : std::max(currentTmax, airT);
        }
    }

    return true;
}


bool Crit3DProject::checkProcesses()
{
    if (! isProjectLoaded())
    {
        errorString = ERROR_STR_MISSING_PROJECT;
        return false;
    }

    if (! DEM.isLoaded)
    {
        errorString = ERROR_STR_MISSING_DEM;
        return false;
    }

    if (!(processes.computeRadiation || processes.computeMeteo
         || processes.computeCrop || processes.computeWater || processes.computeSnow
         || processes.computeHydrall || processes.computeRothC))
    {
        errorString = ERROR_STR_MISSING_PROCESSES;
        return false;
    }

    if (processes.computeCrop && landUnitList.size() == 0)
    {
        errorString = "load land units map before.";
        return false;
    }

    if (processes.computeCrop && !isCropInitialized)
    {
        errorString = ERROR_STR_INITIALIZE_CROP;
        return false;
    }

    if (processes.computeWater && !isCriteria3DInitialized)
    {
        errorString = ERROR_STR_INITIALIZE_WATER3D;
        return false;
    }

    if (processes.computeSnow && !snowMaps.isInitialized && !initializeSnowModel())
    {
        errorString = ERROR_STR_INITIALIZE_SNOW;
        return false;
    }

    if (processes.computeHydrall && !isHydrallInitialized)
    {
        errorString = ERROR_STR_INITIALIZE_HYDRALL;
        return false;
    }

    if (processes.computeRothC && !isRothCInitialized)
    {
        errorString = ERROR_STR_INITIALIZE_ROTHC;
        return false;
    }

    return true;
}


bool Crit3DProject::runModelHour(const QString& hourlyOutputPath, bool isRestart)
{
    if (! isRestart)
    {
        QDateTime myDateTime = getCurrentTime();
        currentSeconds = 0;

        hourlyMeteoMaps->setComputed(false);
        radiationMaps->setComputed(false);

        if (processes.computeMeteo)
        {
            if (! interpolateAndSaveHourlyMeteo(airTemperature, myDateTime, hourlyOutputPath, isSaveOutputRaster()))
                return false;

            if (! interpolateAndSaveHourlyMeteo(precipitation, myDateTime, hourlyOutputPath, isSaveOutputRaster()))
                return false;

            if (! interpolateAndSaveHourlyMeteo(airRelHumidity, myDateTime, hourlyOutputPath, isSaveOutputRaster()))
                return false;

            if (! interpolateAndSaveHourlyMeteo(windScalarIntensity, myDateTime, hourlyOutputPath, isSaveOutputRaster()))
                return false;

            hourlyMeteoMaps->setComputed(true);
            qApp->processEvents();
        }

        if (processes.computeRadiation)
        {
            if (! interpolateAndSaveHourlyMeteo(globalIrradiance, myDateTime, hourlyOutputPath, isSaveOutputRaster()))
                return false;

            qApp->processEvents();
        }

        if (processes.computeSnow)
        {
            // TODO: link evaporation to water flow
            // TODO: link snowmelt to surface water content
            if (! computeSnowModel())
            {
                return false;
            }
            qApp->processEvents();
        }

        if (processes.computeWater)
        {
            // initalize sink / source
            for (unsigned long i = 0; i < nrNodes; i++)
            {
                waterSinkSource[i] = 0.;                    // [m3 s-1]
            }
        }

        if (processes.computeCrop || processes.computeWater || processes.computeHydrall)
        {
            if (! hourlyMeteoMaps->computeET0PMMap(DEM, radiationMaps))
            {
                errorString = "Missing ET0 values.";
                return false;
            }

            if (isSaveOutputRaster())
            {
                saveHourlyMeteoOutput(referenceEvapotranspiration, hourlyOutputPath, myDateTime);
            }

            if (processes.computeWater)
            {
                assignETreal();
            }
            qApp->processEvents();
        }

        if (processes.computeWater)
        {
            assignPrecipitation();

            if (! setSinkSource())
                return false;
        }

        if (modality == MODE_GUI)
            emit updateOutputSignal();
    }

    // soil fluxes
    if (processes.computeWater)
    {
        if (! isRestart)
        {
            logInfo("\nCompute soil fluxes: " + getCurrentTime().toString());
        }
        runWaterFluxes3DModel(3600, isRestart);

        qApp->processEvents();
    }
    else
    {
        currentSeconds = 3600;
    }

    // soil heat
    if (processes.computeHeat)
    {
        //to do;
    }

    return true;
}


bool Crit3DProject::saveModelsState(QString &dirName)
{
    if (! checkProcesses())
        return false;

    QString statePath = getProjectPath() + PATH_STATES;
    if (! QDir(statePath).exists())
    {
        QDir().mkdir(statePath);
    }

    char hourStr[3];
    //sprintf(hourStr, "%02d", getCurrentHour());
    snprintf(hourStr, sizeof(hourStr), "%02d", getCurrentHour());
    dirName = getCurrentDate().toString("yyyyMMdd") + "_H" + hourStr;
    QString currentStatePath = statePath + "/" + dirName;
    if (! QDir(currentStatePath).exists())
    {
        QDir().mkdir(currentStatePath);
    }

    if (processes.computeSnow)
    {
        if (! saveSnowModelState(currentStatePath))
            return false;
    }

    if (processes.computeCrop)
    {
        // create crop path
        QString cropPath = currentStatePath + "/crop";
        if (QDir(cropPath).exists())
        {
            QDir(cropPath).removeRecursively();
        }
        QDir().mkdir(cropPath);

        // save degree days (state variable)
        std::string errorStr;
        if (! gis::writeEsriGrid((cropPath + "/degreeDays").toStdString(), &degreeDaysMap, errorStr))
        {
            logError("Error saving degree days map: " + QString::fromStdString(errorStr));
            return false;
        }
    }

    if (processes.computeWater)
    {
        if (! saveSoilWaterState(currentStatePath))
            return false;
    }

    if (processes.computeRothC)
    {
        if (! saveRothCState(currentStatePath))
            return false;
    }

    if (processes.computeHydrall)
    {
        if (! saveHydrallState(currentStatePath))
            return false;
    }

    return true;
}


bool Crit3DProject::saveSoilWaterState(const QString &currentStatePath)
{
    if (! isCriteria3DInitialized)
    {
        logError("Initialize water fluxes model before.");
        return false;
    }

    // check soil layers
    if (layerDepth.size() != nrLayers)
    {
        logError("Wrong number of layers:" + QString::number(nrLayers));
        return false;
    }

    // create water path
    QString waterPath = currentStatePath + "/water";
    if (QDir(waterPath).exists())
    {
        if (! QDir(waterPath).removeRecursively())
        {
            logError("Error deleting water directory.");
        }
    }
    QDir().mkdir(waterPath);

    // save water potential
    gis::Crit3DRasterGrid rasterGrid;
    for (unsigned int i = 0; i < nrLayers; i++)
    {
        if (! computeCriteria3DMap(rasterGrid, waterMatricPotential, i))
        {
            logError();
            return false;
        }

        int depthCm = int(round(layerDepth[i] * 100));
        QString fileName = "WP_" + QString::number(depthCm);
        std::string errorStr;
        if (! gis::writeEsriGrid((waterPath + "/" + fileName).toStdString(), &rasterGrid, errorStr))
        {
            logError("Error saving water potential: " + QString::fromStdString(errorStr));
            return false;
        }
    }

    return true;
}


bool Crit3DProject::saveSnowModelState(const QString &currentStatePath)
{
    if (! snowMaps.isInitialized)
    {
        logError("Initialize snow model before.");
        return false;
    }

    // create snow path
    QString snowPath = currentStatePath + "/snow";
    QDir().mkdir(snowPath);
    QString imgPath = snowPath + "/img";
    QDir().mkdir(imgPath);

    logInfo("Saving snow state: " + currentStatePath);
    std::string errorStr;
    if (! gis::writeEsriGrid((snowPath+"/SWE").toStdString(), snowMaps.getSnowWaterEquivalentMap(), errorStr))
    {
        logError("Error saving water equivalent map: " + QString::fromStdString(errorStr));
        return false;
    }
    // ENVI file
    if (! gis::writeEnviGrid((imgPath+"/SWE").toStdString(), gisSettings.utmZone, snowMaps.getSnowWaterEquivalentMap(), errorStr))
    {
        logError("Error saving water equivalent map (ENVI file): " + QString::fromStdString(errorStr));
        return false;
    }

    if (! gis::writeEsriGrid((snowPath+"/SnowDensity").toStdString(), snowMaps.getSnowDensityMap(), errorStr))
    {
        logError("Error saving age of snow map: " + QString::fromStdString(errorStr));
        return false;
    }
    if (! gis::writeEsriGrid((snowPath+"/SnowAlbedo").toStdString(), snowMaps.getSnowAlbedoMap(), errorStr))
    {
        logError("Error saving age of snow map: " + QString::fromStdString(errorStr));
        return false;
    }
    if (! gis::writeEsriGrid((snowPath+"/SnowSurfaceTemp").toStdString(), snowMaps.getSnowSurfaceTempMap(), errorStr))
    {
        logError("Error saving snow surface temp map: " + QString::fromStdString(errorStr));
        return false;
    }
    if (! gis::writeEsriGrid((snowPath+"/IceContent").toStdString(), snowMaps.getIceContentMap(), errorStr))
    {
        logError("Error saving ice content map: " + QString::fromStdString(errorStr));
        return false;
    }
    if (! gis::writeEsriGrid((snowPath+"/LWContent").toStdString(), snowMaps.getLWContentMap(), errorStr))
    {
        logError("Error saving LW content map: " + QString::fromStdString(errorStr));
        return false;
    }
    if (! gis::writeEsriGrid((snowPath+"/InternalEnergy").toStdString(), snowMaps.getInternalEnergyMap(), errorStr))
    {
        logError("Error saving internal energy map: " + QString::fromStdString(errorStr));
        return false;
    }
    if (! gis::writeEsriGrid((snowPath+"/SurfaceInternalEnergy").toStdString(), snowMaps.getSurfaceEnergyMap(), errorStr))
    {
        logError("Error saving surface energy map: " + QString::fromStdString(errorStr));
        return false;
    }

    return true;
}

bool Crit3DProject::saveRothCState(const QString &currentStatePath)
{
    if (! isRothCInitialized)
    {
        logError("Initialize rothC model before.");
        return false;
    }

    // create rothC path
    QString rothCPath = currentStatePath + "/rothC";
    QDir().mkdir(rothCPath);

    logInfo("Saving rothC state: " + currentStatePath);
    std::string errorStr;
    if (!gis::writeEsriGrid((rothCPath+"/DPM").toStdString(), rothCModel.maps.getDPM(), errorStr))
    {
        logError("Error saving decomposable plant material map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((rothCPath+"/RPM").toStdString(), rothCModel.maps.getRPM(), errorStr))
    {
        logError("Error saving resistant plant material map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((rothCPath+"/BIO").toStdString(), rothCModel.maps.getBIO(), errorStr))
    {
        logError("Error saving microbial biomass map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((rothCPath+"/HUM").toStdString(), rothCModel.maps.getHUM(), errorStr))
    {
        logError("Error saving humified organic matter map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((rothCPath+"/IOM").toStdString(), rothCModel.maps.getIOM(), errorStr))
    {
        logError("Error saving inert organic matter map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((rothCPath+"/SOC").toStdString(), rothCModel.maps.getSOC(), errorStr))
    {
        logError("Error saving soil organic carbon map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((rothCPath+"/monthlyFAW").toStdString(), &monthlyFAW, errorStr))
    {
        logError("Error saving monthly FAW map: " + QString::fromStdString(errorStr));
        return false;
    }

    return true;
}


bool Crit3DProject::saveHydrallState(const QString &currentStatePath)
{
    if (! isHydrallInitialized)
    {
        logError("Initialize hydrall model before.");
        return false;
    }

    // create hydrall path
    QString hydrallPath = currentStatePath + "/hydrall";
    QDir().mkdir(hydrallPath);

    logInfo("Saving hydrall state: " + currentStatePath);
    std::string errorStr;
    if (!gis::writeEsriGrid((hydrallPath+"/treeNPP").toStdString(), hydrallMaps.treeNetPrimaryProduction, errorStr))
    {
        logError("Error saving tree net primary production map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/understoreyNPP").toStdString(), hydrallMaps.understoreyNetPrimaryProduction, errorStr))
    {
        logError("Error saving understorey net primary production map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/treeFoliage").toStdString(), hydrallMaps.treeBiomassFoliage, errorStr))
    {
        logError("Error saving tree foliage biomass map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/treeRoot").toStdString(), hydrallMaps.treeBiomassRoot, errorStr))
    {
        logError("Error saving tree root biomass map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/treeStand").toStdString(), hydrallMaps.treeBiomassSapwood, errorStr))
    {
        logError("Error saving tree sapwood biomass map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/understoreyFoliage").toStdString(), hydrallMaps.understoreyBiomassFoliage, errorStr))
    {
        logError("Error saving understorey foliage biomass map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/understoreyRoot").toStdString(), hydrallMaps.understoreyBiomassRoot, errorStr))
    {
        logError("Error saving understorey root biomass map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/yearlyET0").toStdString(), hydrallMaps.yearlyET0, errorStr))
    {
        logError("Error saving yearly ET0 map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/yearlyPrec").toStdString(), hydrallMaps.yearlyPrec, errorStr))
    {
        logError("Error saving yearly prec map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/last30daysT").toStdString(), &mapLast30DaysTAvg, errorStr))
    {
        logError("Error saving average last 30 days temperature map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/treeHeight").toStdString(), hydrallMaps.plantHeight, errorStr))
    {
        logError("Error saving tree height map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/outputC").toStdString(), hydrallMaps.outputC, errorStr))
    {
        logError("Error saving carbon output map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/carbonStock").toStdString(), hydrallMaps.carbonStock, errorStr))
    {
        logError("Error saving carbon stock map: " + QString::fromStdString(errorStr));
        return false;
    }

    if (!gis::writeEsriGrid((hydrallPath+"/internalCarbonStorage").toStdString(), hydrallMaps.internalCarbonStorage, errorStr))
    {
        logError("Error saving internal carbon storage map: " + QString::fromStdString(errorStr));
        return false;
    }

    //other maps tbd

    return true;
}


bool Crit3DProject::getAllSavedState(QList<QString> &stateList)
{
    QString statesPath = getProjectPath() + PATH_STATES;
    QDir dir(statesPath);
    if (! dir.exists())
    {
        errorString = "STATES directory is missing: " + statesPath;
        return false;
    }
    // only directories, filter by name
    QFileInfoList list = dir.entryInfoList(QDir::AllDirs | QDir::NoDot | QDir::NoDotDot | QDir::NoSymLinks, QDir::Name);

    if (list.size() == 0)
    {
        errorString = "STATES directory is empty: " + statesPath;
        return false;
    }

    for (int i=0; i < list.size(); i++)
    {
        if (list[i].baseName().size() == 12)
        {
            stateList << list[i].baseName();
        }
    }

    return true;
}


bool Crit3DProject::loadModelState(const QString& statePath)
{
    const QDir stateDir(statePath);
    if (! stateDir.exists())
    {
        errorString = "This state does not exist: " + statePath;
        return false;
    }

    // set current date/hour
    const QString stateStr = getFileName(statePath);
    const QDateTime dateTime = QDateTime::fromString(stateStr, "yyyyMMdd_'H'hh");

    if (! dateTime.isValid())
    {
        errorString = "Invalid state date/time: " + stateStr;
        return false;
    }

    setCurrentDate(dateTime.date());
    setCurrentHour(dateTime.time().hour());

    logInfo("\nLoad state of " + getCurrentDate().toString("yyyy-MM-dd") + " H"+ QString::number(getCurrentHour()));

    std::string errorStr, fileName;
    gis::Crit3DRasterGrid tmpRaster;

    bool isProcessesDefined = (isSnowInitialized || isCropInitialized || isCriteria3DInitialized
                               || isHydrallInitialized || isRothCInitialized);

    // snow model
    const QString snowPath = statePath + "/snow";
    QDir snowDir(snowPath);
    if (snowDir.exists() && (!isProcessesDefined || isSnowInitialized))
    {
        if (! initializeSnowModel())
            return false;

        fileName = snowPath.toStdString() + "/SWE";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong Snow SWE map:\n" + QString::fromStdString(errorStr);
            snowMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, snowMaps.getSnowWaterEquivalentMap(), DEM.header, aggrAverage, 0.1f);

        fileName = snowPath.toStdString() + "/IceContent";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong Snow IceContent map:\n" + QString::fromStdString(errorStr);
            snowMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, snowMaps.getIceContentMap(), DEM.header, aggrAverage, 0.1f);

        fileName = snowPath.toStdString() + "/InternalEnergy";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong Snow InternalEnergy map:\n" + QString::fromStdString(errorStr);
            snowMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, snowMaps.getInternalEnergyMap(), DEM.header, aggrAverage, 0.1f);

        fileName = snowPath.toStdString() + "/LWContent";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong Snow LWContent map:\n" + QString::fromStdString(errorStr);
            snowMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, snowMaps.getLWContentMap(), DEM.header, aggrAverage, 0.1f);

        fileName = snowPath.toStdString() + "/SnowSurfaceTemp";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong Snow SurfaceTemp map:\n" + QString::fromStdString(errorStr);
            snowMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, snowMaps.getSnowSurfaceTempMap(), DEM.header, aggrAverage, 0.1f);

        fileName = snowPath.toStdString() + "/SurfaceInternalEnergy";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong Snow SurfaceInternalEnergy map:\n" + QString::fromStdString(errorStr);
            snowMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, snowMaps.getSurfaceEnergyMap(), DEM.header, aggrAverage, 0.1f);

        // snow density and albedo (not mandatory)
        fileName = snowPath.toStdString() + "/SnowDensity";
        if (gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            gis::resampleGrid(tmpRaster, snowMaps.getSnowDensityMap(), DEM.header, aggrAverage, 0.1f);
        }

        fileName = snowPath.toStdString() + "/SnowAlbedo";
        if (gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            gis::resampleGrid(tmpRaster, snowMaps.getSnowAlbedoMap(), DEM.header, aggrAverage, 0.1f);
        }

        snowMaps.updateSnowModel();
        snowMaps.updateRangeMaps();

        processes.setComputeSnow(true);
    }

    // crop model
    const QString cropPath = statePath + "/crop";
    QDir cropDir(cropPath);
    if (cropDir.exists() && (!isProcessesDefined || isCropInitialized))
    {
        gis::Crit3DRasterGrid myDegreeDaysMap;
        fileName = cropPath.toStdString() + "/degreeDays";
        if (! gis::readEsriGridFlt(fileName, &myDegreeDaysMap, errorStr))
        {
            errorString = "Wrong degree days map:\n" + QString::fromStdString(errorStr);
            return false;
        }

        if (! initializeCropFromDegreeDays(myDegreeDaysMap))
            return false;

        processes.setComputeCrop(true);
    }

    // water fluxes
    const QString waterPath = statePath + "/water";
    QDir waterDir(waterPath);
    if (waterDir.exists() && (!isProcessesDefined || isCriteria3DInitialized))
    {
        processes.setComputeWater(true);

        if (! loadWaterPotentialState(waterPath))
        {
            isCriteria3DInitialized = false;
            processes.setComputeWater(false);
            return false;
        }

        totalMassBalanceError = 0.;
    }

    // RothC model
    const QString rothCPath = statePath + "/rothC";
    QDir rothCDir(rothCPath);
    if (rothCDir.exists() && (!isProcessesDefined || isRothCInitialized))
    {
        if (! initializeRothC())
        {
            errorString = "Unable to initialize RothC model.\n" + errorString;
            return false;
        }

        // not mandatory for state restart
        loadRothCTempMaps();
        loadRothCBICMaps();

        fileName = rothCPath.toStdString() + "/DPM";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC decomposable plant matter map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        gis::resampleGrid(tmpRaster, rothCModel.maps.decomposablePlantMaterial, DEM.header, aggrAverage, 0.1f);

        fileName = rothCPath.toStdString() + "/RPM";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC resistant plant matter map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        gis::resampleGrid(tmpRaster, rothCModel.maps.resistantPlantMaterial, DEM.header, aggrAverage, 0.1f);

        fileName = rothCPath.toStdString() + "/BIO";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC microbial biomass map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        gis::resampleGrid(tmpRaster, rothCModel.maps.microbialBiomass, DEM.header, aggrAverage, 0.1f);

        fileName = rothCPath.toStdString() + "/HUM";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC humified organic matter map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        gis::resampleGrid(tmpRaster, rothCModel.maps.humifiedOrganicMatter, DEM.header, aggrAverage, 0.1f);

        fileName = rothCPath.toStdString() + "/SOC";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC soil organic carbon map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        gis::resampleGrid(tmpRaster, rothCModel.maps.soilOrganicMatter, DEM.header, aggrAverage, 0.1f);

        fileName = rothCPath.toStdString() + "/IOM";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC inert organic matter map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        gis::resampleGrid(tmpRaster, rothCModel.maps.inertOrganicMatter, DEM.header, aggrAverage, 0.1f);


        fileName = rothCPath.toStdString() + "/monthlyFAW";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong RothC monthly FAW map:\n" + QString::fromStdString(errorStr);
            monthlyFAW.isLoaded = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, &monthlyFAW, DEM.header, aggrAverage, 0.1f);

        processes.setComputeRothC(true);
        isRothCInitialized = true;
    }

    // hydrall model
    const QString hydrallPath = statePath + "/hydrall";
    QDir hydrallDir(hydrallPath);
    if (hydrallDir.exists() && (!isProcessesDefined || isHydrallInitialized))
    {
        fileName = hydrallPath.toStdString() + "/treeNPP";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall tree net primary production map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.treeNetPrimaryProduction, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/understoreyNPP";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall understorey net primary production map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.understoreyNetPrimaryProduction, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/treeFoliage";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall tree foliage biomass map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.treeBiomassFoliage, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/treeRoot";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall tree root biomass map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.treeBiomassRoot, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/treeStand";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall tree sapwood biomass map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.treeBiomassSapwood, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/understoreyFoliage";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall understorey foliage biomass map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.understoreyBiomassFoliage, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/understoreyRoot";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall understorey root biomass map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.understoreyBiomassRoot, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/yearlyET0";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall yearly ET0 map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.yearlyET0, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/yearlyPrec";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall yearly prec map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.yearlyPrec, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/last30daysT";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall last 30 days average temperature map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, &mapLast30DaysTAvg, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/treeHeight";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall tree height map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.plantHeight, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/carbonStock";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall carbon stock map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.carbonStock, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/outputC";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall C soil map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.outputC, DEM.header, aggrAverage, 0.1f);

        fileName = hydrallPath.toStdString() + "/internalCarbonStorage";
        if (! gis::readEsriGridFlt(fileName, &tmpRaster, errorStr))
        {
            errorString = "Wrong hydrall internal carbon storage map:\n" + QString::fromStdString(errorStr);
            hydrallMaps.isInitialized = false;
            return false;
        }
        gis::resampleGrid(tmpRaster, hydrallMaps.internalCarbonStorage, DEM.header, aggrAverage, 0.1f);

        initializeHydrallConversionVector();

        processes.setComputeHydrall(true);
        isHydrallInitialized = true;
    }

    logInfo("Current date is: " + getCurrentDate().toString("yyyy-MM-dd") + " hour: " + QString::number(getCurrentHour()));

    return true;
}


bool Crit3DProject::loadWaterPotentialState(QString waterPath)
{
    QDir waterDir(waterPath);

    QStringList filters ("*.flt");
    QFileInfoList fileList = waterDir.entryInfoList (filters);
    if (fileList.isEmpty())
    {
        errorString = "Water directory is empty.";
        return false;
    }

    if (! isCriteria3DInitialized)
    {
        logWarning("The water flow model will be initialized with the current settings.");
        if (! initialize3DModel())
        {
            clearWaterBalance3D();
            return false;
        }
    }

    std::vector<int> depthList;
    for (unsigned i = 0; i < (unsigned)fileList.size(); i++)
    {
        QString fileName = fileList.at(i).fileName();
        QString leftFileName = fileName.left(fileName.size() - 4);
        QString depthStr = leftFileName.right(leftFileName.size() - 3);
        bool isOk;
        int currentDepth = depthStr.toInt(&isOk);
        if (isOk)
        {
            depthList.push_back(currentDepth);
        }
    }

    if (depthList.empty())
    {
        errorString = "Missing depth in water potential fileName.";
        return false;
    }

    std::sort(depthList.begin(), depthList.end());
    double maxReadingDepth = *std::max_element(depthList.begin(), depthList.end()) / 100.;      // [m]
    double maxDepth = layerDepth[nrLayers-1];                                                   // [m]

    // check on data presence
    if (computationSoilDepth > 0)
    {
        double deltaDepth = std::max(0., maxDepth - maxReadingDepth);
        if ( (1. - deltaDepth/maxDepth) * 100 < meteoSettings->getMinimumPercentage() )
        {
            errorString = "Water potential data is not enough to cover the computation depth: "
                          + QString::number(computationSoilDepth) + " m";
            return false;
        }
    }

    std::vector<gis::Crit3DRasterGrid*> waterPotentialMapList;
    for (unsigned i = 0; i < depthList.size(); i++)
    {
        std::string fileName = waterPath.toStdString() + "/WP_" + std::to_string(depthList[i]);
        std::string errorStr;
        gis::Crit3DRasterGrid *currentWaterPotentialMap = new gis::Crit3DRasterGrid();
        if (! gis::readEsriGridFlt(fileName, currentWaterPotentialMap, errorStr))
        {
            errorString = "Wrong water potential map:\n" + QString::fromStdString(errorStr);
            return false;
        }
        waterPotentialMapList.push_back(currentWaterPotentialMap);
    }

    std::string errorName = "";
    for (unsigned int layer = 0; layer < nrLayers; layer ++)
    {
        int currentDepthCm = int(round(layerDepth[layer] * 100));
        int lastDepthIndex = int(depthList.size()) - 1;
        int layer0, layer1;
        double w0, w1;
        int i = 0;

        while (currentDepthCm > depthList[i] && i < lastDepthIndex)
        {
            i++;
        }

        if (currentDepthCm == depthList[i])
        {
            layer0 = i;
            layer1 = i;
        }
        else
        {
            if (currentDepthCm > depthList[i])
            {
                layer0 = i;
                layer1 = std::min(i+1, lastDepthIndex);
            }
            else
            {
                layer0 = std::max(0, i-1);
                layer1 = i;
            }
        }

        int delta = depthList[layer1] - depthList[layer0];
        bool deltaFlag = (delta == 0);

        w0 = deltaFlag ? 1 : (currentDepthCm - depthList[layer0]) / delta;
        w1 = deltaFlag ? 0 : 1 - w0;

        double x, y;
        float flag = waterPotentialMapList.at(layer0)->header.flag;

        for (int row = 0; row < indexMap.at(layer).header.nrRows; row++)
        {
            for (int col = 0; col < indexMap.at(layer).header.nrCols; col++)
            {
                long index = long(indexMap.at(layer).value[row][col]);
                if (index == long(indexMap.at(layer).header.flag))
                    continue;

                float waterPotential = NODATA;

                gis::getUtmXYFromRowCol(indexMap.at(layer).header, row, col, &x, &y);
                float wp0 = gis::getValueFromXY(*(waterPotentialMapList.at(layer0)), x, y);

                if (! isEqual(wp0, flag))
                {
                    // valid value
                    waterPotential = wp0;
                    if (w1 > 0)
                    {
                        float wp1 = gis::getValueFromXY(*(waterPotentialMapList.at(layer1)), x, y);
                        if (! isEqual(wp1, flag))
                        {
                            waterPotential = (w0 * wp0) + (w1 * wp1);
                        }
                    }
                }
                else
                {
                    // search first valid value
                    int lastDataLayer = layer0 - 1;
                    while (isEqual(wp0, flag) && lastDataLayer > 0)
                    {
                        wp0 = gis::getValueFromXY(*(waterPotentialMapList.at(lastDataLayer)), x, y);
                        if (isEqual(wp0, flag))
                        {
                            lastDataLayer--;
                        }
                    }

                    if (lastDataLayer == 0)
                    {
                        errorString = "Missing water potential data in row, col: "
                                      + QString::number(row) + ", " +  QString::number(col);
                        //return false;
                    }

                    double deltaDepth = (currentDepthCm - depthList[lastDataLayer]) / 100.;
                    if ( (1. - deltaDepth/maxDepth) * 100 < meteoSettings->getMinimumPercentage())
                    {
                        errorString = "The water potential data is not enough to cover the data in row, col: "
                                        + QString::number(row) + ", " +  QString::number(col);
                        //return false;
                    }

                    if (! isEqual(wp0, flag))
                    {
                        waterPotential = wp0;
                    }
                }

                if (! isEqual(waterPotential, NODATA))
                {
                    auto myResult = soilFluxes3D::setNodeMatricPotential(index, waterPotential);
                    if(soilFluxes3D::getSF3DerrorName(myResult, errorName))
                    {
                        errorString = "Error in setMatricPotential: " + QString::fromStdString(errorName) + " in row:"
                                      + QString::number(row) + " col:" + QString::number(col);
                        return false;
                    }
                }
            }
        }
    }

    return true;
}


bool Crit3DProject::writeOutputPointsTables()
{
    if (outputPointsDbHandler == nullptr)
    {
        errorString = "Open output DB before.";
        return false;
    }

    for (unsigned int i = 0; i < outputPoints.size(); i++)
    {
        if (!outputPoints[i].active)
            continue;

        QString tableName = QString::fromStdString(outputPoints[i].id);
        if (! outputPointsDbHandler->createTable(tableName, errorString))
            return false;

        if (processes.computeMeteo)
        {
            if (! outputPointsDbHandler->addColumn(tableName, airTemperature, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, precipitation, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, airRelHumidity, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, windScalarIntensity, errorString)) return false;
        }
        if (processes.computeRadiation)
        {
            if (! outputPointsDbHandler->addColumn(tableName, atmTransmissivity, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, globalIrradiance, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, directIrradiance, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, diffuseIrradiance, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, reflectedIrradiance, errorString)) return false;
        }
        if (processes.computeSnow)
        {
            if (! outputPointsDbHandler->addColumn(tableName, snowWaterEquivalent, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, snowFall, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, snowMelt, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, snowSurfaceTemperature, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, snowSurfaceEnergy, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, snowInternalEnergy, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, sensibleHeat, errorString)) return false;
            if (! outputPointsDbHandler->addColumn(tableName, latentHeat, errorString)) return false;
        }
        if (processes.computeWater)
        {
            for (int l = 0; l < (int)waterContentDepth.size(); l++)
            {
                int depth_cm = waterContentDepth[l];
                if (! outputPointsDbHandler->addCriteria3DColumn(tableName, volumetricWaterContent, depth_cm, errorString))
                    return false;
            }

            for (int l = 0; l < (int)waterPotentialDepth.size(); l++)
            {
                int depth_cm = waterPotentialDepth[l];
                if (! outputPointsDbHandler->addCriteria3DColumn(tableName, waterMatricPotential, depth_cm, errorString))
                    return false;
            }

            for (int l = 0; l < (int)degreeOfSaturationDepth.size(); l++)
            {
                int depth_cm = degreeOfSaturationDepth[l];
                if (! outputPointsDbHandler->addCriteria3DColumn(tableName, degreeOfSaturation, depth_cm, errorString))
                    return false;
            }

            for (int l = 0; l < (int)factorOfSafetyDepth.size(); l++)
            {
                int depth_cm = factorOfSafetyDepth[l];
                if (! outputPointsDbHandler->addCriteria3DColumn(tableName, factorOfSafety, depth_cm, errorString))
                    return false;
            }
        }
    }

    return true;
}


bool Crit3DProject::writeOutputPointsData()
{
    QString tableName;
    std::vector<meteoVariable> meteoVarList;
    std::vector<float> meteoValuesList;
    std::vector<float> criteria3dValuesList;

    if (processes.computeMeteo)
    {
        meteoVarList.push_back(airTemperature);
        meteoVarList.push_back(precipitation);
        meteoVarList.push_back(airRelHumidity);
        meteoVarList.push_back(windScalarIntensity);
    }
    if (processes.computeRadiation)
    {
        meteoVarList.push_back(atmTransmissivity);
        meteoVarList.push_back(globalIrradiance);
        meteoVarList.push_back(directIrradiance);
        meteoVarList.push_back(diffuseIrradiance);
        meteoVarList.push_back(reflectedIrradiance);
    }
    if (processes.computeSnow)
    {
        meteoVarList.push_back(snowWaterEquivalent);
        meteoVarList.push_back(snowFall);
        meteoVarList.push_back(snowMelt);
        meteoVarList.push_back(snowSurfaceTemperature);
        meteoVarList.push_back(snowSurfaceEnergy);
        meteoVarList.push_back(snowInternalEnergy);
        meteoVarList.push_back(sensibleHeat);
        meteoVarList.push_back(latentHeat);
    }

    for (unsigned int i = 0; i < outputPoints.size(); i++)
    {
        if (!outputPoints[i].active)
            continue;

        double x = outputPoints[i].utm.x;
        double y = outputPoints[i].utm.y;
        tableName = QString::fromStdString(outputPoints[i].id);

        if (processes.computeMeteo)
        {
            meteoValuesList.push_back(hourlyMeteoMaps->mapHourlyTair->getValueFromXY(x, y));
            meteoValuesList.push_back(hourlyMeteoMaps->mapHourlyPrec->getValueFromXY(x, y));
            meteoValuesList.push_back(hourlyMeteoMaps->mapHourlyRelHum->getValueFromXY(x, y));
            meteoValuesList.push_back(hourlyMeteoMaps->mapHourlyWindScalarInt->getValueFromXY(x, y));
        }
        if (processes.computeRadiation)
        {
            meteoValuesList.push_back(radiationMaps->transmissivityMap->getValueFromXY(x, y));
            meteoValuesList.push_back(radiationMaps->globalRadiationMap->getValueFromXY(x, y));
            meteoValuesList.push_back(radiationMaps->beamRadiationMap->getValueFromXY(x, y));
            meteoValuesList.push_back(radiationMaps->diffuseRadiationMap->getValueFromXY(x, y));
            meteoValuesList.push_back(radiationMaps->reflectedRadiationMap->getValueFromXY(x, y));
        }
        if (processes.computeSnow)
        {
            meteoValuesList.push_back(snowMaps.getSnowWaterEquivalentMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getSnowFallMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getSnowMeltMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getSnowSurfaceTempMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getSurfaceEnergyMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getInternalEnergyMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getSensibleHeatMap()->getValueFromXY(x, y));
            meteoValuesList.push_back(snowMaps.getLatentHeatMap()->getValueFromXY(x, y));
        }
        if (processes.computeWater)
        {
            int row, col;
            gis::getRowColFromXY(DEM.header, x, y, &row, &col);

            appendCriteria3DOutputValue(volumetricWaterContent, row, col, waterContentDepth, criteria3dValuesList);
            appendCriteria3DOutputValue(waterMatricPotential, row, col, waterPotentialDepth, criteria3dValuesList);
            appendCriteria3DOutputValue(degreeOfSaturation, row, col, degreeOfSaturationDepth, criteria3dValuesList);
            appendCriteria3DOutputValue(factorOfSafety, row, col, factorOfSafetyDepth, criteria3dValuesList);
        }

        if (! outputPointsDbHandler->saveHourlyMeteoData(tableName, getCurrentTime(), meteoVarList, meteoValuesList, errorString))
        {
            return false;
        }
        if (! outputPointsDbHandler->saveHourlyCriteria3D_Data(tableName, getCurrentTime(), criteria3dValuesList,
                                                              waterContentDepth, waterPotentialDepth,
                                                              degreeOfSaturationDepth, factorOfSafetyDepth, errorString))
        {
            return false;
        }

        meteoValuesList.clear();
        criteria3dValuesList.clear();
    }

    meteoVarList.clear();

    return true;
}

void Crit3DProject::appendCriteria3DOutputValue(criteria3DVariable myVar, int row, int col,
                                                const std::vector<int>& depthList, std::vector<float>& outputList)
{
    outputList.reserve(outputList.size() + depthList.size());

    for (const int depthCm : depthList)
    {
        float value = NODATA;

        // [cm] -> [m]
        const double depth = depthCm * 0.01;

        const int layerIndex = getSoilLayerIndex(depth);

        if (layerIndex != int(NODATA))
        {
            const auto& raster = indexMap.at(layerIndex);

            const long nodeIndex = raster.value[row][col];

            if (nodeIndex != raster.header.flag)
            {
                if (myVar == factorOfSafety)
                    value = computeFactorOfSafety(row, col, layerIndex);
                else
                    value = getCriteria3DVar(myVar, nodeIndex);
            }
        }

        outputList.push_back(value);
    }
}


bool Crit3DProject::writeMeteoPointsProperties(const QList<QString> &joinedPropertiesList, const QList<QString> &csvFields,
                                              const QList<QList<QString>> &csvData)
{
    QList<QString> propertiesList;
    QList<int> posValues;

    for (int i = 0; i < joinedPropertiesList.size(); i++)
    {
        QList<QString> couple = joinedPropertiesList[i].split("-->");
        QString pragaProperty = couple[0];
        QString csvProperty = couple[1];
        int pos = csvFields.indexOf(csvProperty);
        if (pos != -1)
        {
            propertiesList << pragaProperty;
            posValues << pos;
        }
    }

    for (int row = 0; row < csvData.size(); row++)
    {
        QList<QString> csvDataList;

        for (int j = 0; j < posValues.size(); j++)
        {
            csvDataList << csvData[row][posValues[j]];
        }

        if (! meteoPointsDbHandler->updatePointProperties(propertiesList, csvDataList))
        {
            errorString = meteoPointsDbHandler->getErrorString();
            return false;
        }
    }

    return true;
}


//------------------------------------- 3D geometry and color --------------------------------------

void Crit3DProject::clearGlGeometry()
{
    if (openGlGeometry != nullptr)
    {
        openGlGeometry->clearGeometry();
        delete openGlGeometry;
        openGlGeometry = nullptr;
    }
}


bool Crit3DProject::initializeGlGeometry()
{
    if (! DEM.isLoaded)
    {
        errorString = ERROR_STR_MISSING_DEM;
        return false;
    }

    if (radiationMaps == nullptr || radiationMaps->slopeMap == nullptr
        || radiationMaps->aspectMap == nullptr)
    {
        errorString = "Missing slope/aspect maps.";
        return false;
    }

    clearGlGeometry();
    openGlGeometry = new Crit3DGeometry();

    // set center
    gis::Crit3DPoint center = DEM.getCenter();
    gis::updateMinMaxRasterGrid(&DEM);

    const float zCenter = (DEM.maximum + DEM.minimum) * 0.5f;
    openGlGeometry->setCenter(float(center.utm.x), float(center.utm.y), zCenter);

    // set dimension
    const float dx = float(DEM.header.nrCols * DEM.header.cellSize);
    const float dy = float(DEM.header.nrRows * DEM.header.cellSize);
    const float dz = DEM.maximum + DEM.minimum;
    openGlGeometry->setDimension(dx, dy);

    const float magnify = ((dx + dy) * 0.5f) / (dz * 10.f);
    openGlGeometry->setMagnify(std::min(5.f, std::max(1.f, magnify)));

    const float slopeAmplification = 120.f / std::max(radiationMaps->slopeMap->maximum, 1.f);

    // set triangles
    gis::Crit3DPoint p1, p2, p3;
    Crit3DColor *c1, *c2, *c3;
    Crit3DColor sc1, sc2, sc3;

    for (long row = 0; row < DEM.header.nrRows; row++)
    {
        for (long col = 0; col < DEM.header.nrCols; col++)
        {
            const float z1 = DEM.getValueFromRowCol(row, col);
            if (isEqual(z1, DEM.header.flag))
                continue;

            double x, y;
            DEM.getXY(row, col, x, y);
            p1 = gis::Crit3DPoint(x, y, z1);
            c1 = DEM.colorScale.getColor(z1);
            shadowDtmColor(*c1, sc1, slopeAmplification, row, col);

            const float z3 = DEM.getValueFromRowCol(row+1, col+1);
            if (isEqual(z3, DEM.header.flag))
                continue;

            DEM.getXY(row+1, col+1, x, y);
            p3 = gis::Crit3DPoint(x, y, z3);
            c3 = DEM.colorScale.getColor(z3);
            shadowDtmColor(*c3, sc3, slopeAmplification, row+1, col+1);

            const float z2 = DEM.getValueFromRowCol(row+1, col);
            if (! isEqual(z2, DEM.header.flag))
            {
                DEM.getXY(row+1, col, x, y);
                p2 = gis::Crit3DPoint(x, y, z2);
                c2 = DEM.colorScale.getColor(z2);
                shadowDtmColor(*c2, sc2, slopeAmplification, row+1, col);
                openGlGeometry->addTriangle(p1, p2, p3, sc1, sc2, sc3);
            }

            const float z4 = DEM.getValueFromRowCol(row, col+1);
            if (! isEqual(z4, DEM.header.flag))
            {
                DEM.getXY(row, col+1, x, y);
                p2 = gis::Crit3DPoint(x, y, z4);
                c2 = DEM.colorScale.getColor(z4);
                shadowDtmColor(*c2, sc2, slopeAmplification, row, col+1);
                openGlGeometry->addTriangle(p3, p2, p1, sc3, sc2, sc1);
            }
        }
    }

    return true;
}


void Crit3DProject::shadowDtmColor(const Crit3DColor &colorIn, Crit3DColor &colorOut, float slopeAmplification, int row, int col)
{
    colorOut.red = colorIn.red;
    colorOut.green = colorIn.green;
    colorOut.blue = colorIn.blue;

    const float aspect = radiationMaps->aspectMap->getValueFromRowCol(row, col);
    if (isEqual(aspect, radiationMaps->aspectMap->header.flag))
        return;

    const float slopeDegree = radiationMaps->slopeMap->getValueFromRowCol(row, col);
    if (isEqual(slopeDegree, radiationMaps->slopeMap->header.flag))
        return;

    const float shadow = -cos(aspect * DEG_TO_RAD) * std::max(6.f, slopeDegree * slopeAmplification);

    colorOut.red = std::min(255, std::max(0, int(colorOut.red + shadow)));
    colorOut.green = std::min(255, std::max(0, int(colorOut.green + shadow)));
    colorOut.blue = std::min(255, std::max(0, int(colorOut.blue + shadow)));

    if (slopeDegree > openGlGeometry->artifactSlope())
    {
        colorOut.red = std::min(255, std::max(0, int((colorOut.red + 256) * 0.5)));
        colorOut.green = std::min(255, std::max(0, int((colorOut.green + 256) * 0.5)));
        colorOut.blue = std::min(255, std::max(0, int((colorOut.blue + 256) * 0.5)));
    }
}


void Crit3DProject::getMixedColor(gis::Crit3DRasterGrid *rasterPointer, int row, int col, double variableRange,
                                         const Crit3DColor& dtmColor, Crit3DColor& otutColor)
{
    const double DEFAULT_ALPHA = 0.8;
    const double ALPHA_POW = 0.1;

    const float value = rasterPointer->getValueFromRowCol(row, col);
    if (isEqual(value, rasterPointer->header.flag))
    {
        otutColor = dtmColor;
        return;
    }

    Crit3DColor* variableColor = rasterPointer->colorScale.getColor(value);
    double alpha = DEFAULT_ALPHA;

    if (rasterPointer->colorScale.isTransparent())
    {
        const double delta = std::max(0., value - rasterPointer->colorScale.minimum());
        alpha = std::min(1., delta/variableRange);
        alpha = DEFAULT_ALPHA * pow(alpha, ALPHA_POW);
    }

    // check outliers
    if ( (rasterPointer->colorScale.isHideMinimum() && value < rasterPointer->colorScale.minimum())
        || (rasterPointer->colorScale.isHideZero() && isEqual(value, 0.f)) )
            alpha = 0;

    mixColors(dtmColor, *variableColor, otutColor, static_cast<float>(alpha));
}


bool Crit3DProject::update3DColors(gis::Crit3DRasterGrid *rasterPointer)
{
    if (openGlGeometry == nullptr)
    {
        errorString = "Initialize 3D openGlGeometry before.";
        return false;
    }

    if (radiationMaps == nullptr || radiationMaps->slopeMap == nullptr
        || radiationMaps->aspectMap == nullptr)
    {
        errorString = "Missing slope/aspect maps.";
        return false;
    }

    const long nrRows = DEM.header.nrRows;
    const long nrCols = DEM.header.nrCols;
    const float flag = DEM.header.flag;

    const bool isShowVariable = (rasterPointer != nullptr
                                 && rasterPointer->header.isEqualTo(DEM.header));

    double variableRange = 0;
    if (isShowVariable)
    {
        variableRange = std::max(EPSILON, rasterPointer->colorScale.maximum()
                                 - rasterPointer->colorScale.minimum());
    }

    const float slopeAmplification = 120.f / std::max(radiationMaps->slopeMap->maximum, 1.f);

    // map of final color of each cell, computed only once
    std::vector<Crit3DColor> cellColors(size_t(nrRows) * size_t(nrCols));

    Crit3DColor tmpColor;
    for (long row = 0; row < nrRows; row++)
    {
        for (long col = 0; col < nrCols; col++)
        {
            const float z = DEM.getValueFromRowCol(row, col);
            if (isEqual(z, flag))
                continue;

            const Crit3DColor *dtmColor = DEM.colorScale.getColor(z);
            if (isShowVariable)
                getMixedColor(rasterPointer, row, col, variableRange, *dtmColor, tmpColor);
            else
                tmpColor = *dtmColor;

            shadowDtmColor(tmpColor, cellColors[size_t(row) * nrCols + col],
                           slopeAmplification, row, col);
        }
    }

    // fill the triangles (same vertex order as initializeGlGeometry)
    long vertexIndex = 0;
    for (long row = 0; row < nrRows; row++)
    {
        for (long col = 0; col < nrCols; col++)
        {
            if (isEqual(DEM.getValueFromRowCol(row, col), flag))
                continue;

            if (isEqual(DEM.getValueFromRowCol(row+1, col+1), flag))
                continue;

            const Crit3DColor &color1 = cellColors[size_t(row) * nrCols + col];
            const Crit3DColor &color3 = cellColors[size_t(row+1) * nrCols + (col+1)];

            if (! isEqual(DEM.getValueFromRowCol(row+1, col), flag))
            {
                const Crit3DColor &color2 = cellColors[size_t(row+1) * nrCols + col];

                openGlGeometry->setVertexColor(vertexIndex++, color1);
                openGlGeometry->setVertexColor(vertexIndex++, color2);
                openGlGeometry->setVertexColor(vertexIndex++, color3);
            }

            if (! isEqual(DEM.getValueFromRowCol(row, col+1), flag))
            {
                const Crit3DColor &color2 = cellColors[size_t(row) * nrCols + (col+1)];

                openGlGeometry->setVertexColor(vertexIndex++, color3);
                openGlGeometry->setVertexColor(vertexIndex++, color2);
                openGlGeometry->setVertexColor(vertexIndex++, color1);
            }
        }
    }

    if (vertexIndex != openGlGeometry->vertexCount())
    {
        errorString = "3D geometry out of sync with DEM.";
        return false;
    }

    return true;
}


// -------------------------  SHELL -------------------------

int Crit3DProject::criteria3DShell()
{
    #ifdef _WIN32
        openWinConsole();
    #endif

    printCriteria3DVersion();

    while (!isRequestedExit())
    {
        QString commandLine = getCommandLine("CRITERIA3D");
        if (commandLine != "")
        {
            QList<QString> argumentList = getArgumentList(commandLine);
            if (argumentList.size() > 0)
            {
                int result = executeCommand(argumentList);
                if (result != CRIT3D_OK)
                {
                    logError();
                }
            }
        }
    }

    #ifdef _WIN32
        closeWinConsole();
    #endif

    return CRIT3D_OK;
}


int Crit3DProject::criteria3DBatch(const QString &scriptFileName)
{
    #ifdef _WIN32
        attachOutputToConsole();
    #endif

    printCriteria3DVersion();

    int result = executeScript(scriptFileName);
    if (result != CRIT3D_OK)
    {
        logError();
    }

    logInfo("Batch finished at: " + QDateTime::currentDateTime().toString("yyyy-MM-dd hh:mm:ss"));

    #ifdef _WIN32
        // Send "enter" to release application from the console
        // This is a hack, but if not used the console doesn't know the application has
        // returned. The "enter" key only sent if the console window is in focus.
        if (isConsoleForeground())
            sendEnterKey();
    #endif

    return result;
}


int Crit3DProject::executeScript(const QString &scriptFileName)
{
    if (scriptFileName.isEmpty())
    {
        errorString = "No script file provided.";
        return CRIT3D_ERROR;
    }
    logInfo("Execute script: " + scriptFileName + "\n");

    QFile scriptFile(scriptFileName);
    if(!scriptFile.open(QIODevice::ReadOnly))
    {
        errorString = "Error in opening: " + scriptFileName + " " + scriptFile.errorString();
        return CRIT3D_ERROR;
    }

    while(!scriptFile.atEnd())
    {
        QString cmdLine = scriptFile.readLine();
        QList<QString> argumentList = getArgumentList(cmdLine);

        int result = executeCommand(argumentList);
        if (result != CRIT3D_OK)
            return result;

        logInfo("");
    }
    scriptFile.close();

    return CRIT3D_OK;
}


int Crit3DProject::executeCommand(const QList<QString> &argumentList)
{
    if (argumentList.size() == 0)
        return CRIT3D_OK;

    logInfo(getTimeStamp(argumentList));

    // comment
    if (argumentList[0].at(0) == '#')
        return CRIT3D_OK;

    bool isCommandFound;

    int result = executeSharedCommand(this, argumentList, &isCommandFound);
    if (isCommandFound)
        return result;

    result = executeCriteria3DCommand(argumentList, isCommandFound);
    if (isCommandFound)
        return result;

    errorString = "This is not a valid CRITERIA3D command: " + argumentList[0];
    return CRIT3D_INVALID_COMMAND;
}


int Crit3DProject::printCriteria3DCommandList()
{
    QList<QString> list = getSharedCommandList();

    // criteria3D commands
    list.append("Version         | Criteria3DVersion");
    list.append("Ls              | List");
    list.append("Proj            | OpenProject");
    list.append("State           | LoadState");
    list.append("Thread          | SetThreadNr");
    list.append("Run             | RunModels");
    list.append("Save            | SaveState");

    std::cout << "Available Console commands:" << std::endl;
    std::cout << "(short          | long version)" << std::endl << std::endl;
    for (int i = 0; i < list.size(); i++)
    {
        std::cout << list[i].toStdString() << std::endl;
    }
    std::cout << std::endl;

    return CRIT3D_OK;
}


int Crit3DProject::executeCriteria3DCommand(const QList<QString> &argumentList, bool &isCommandFound)
{
    isCommandFound = false;
    if (argumentList.empty())
        return CRIT3D_INVALID_COMMAND;

    QString command = argumentList[0].toUpper();

    if (command == "?" || command == "LISTCOMMANDS")
    {
        isCommandFound = true;
        return printCriteria3DCommandList();
    }
    if (command == "VERSION" || command == "CRITERIA3DVERSION")
    {
        isCommandFound = true;
        return printCriteria3DVersion();
    }
    else if (command == "PROJ" || command == "OPENPROJECT")
    {
        isCommandFound = true;
        return cmdOpenCriteria3DProject(argumentList);
    }
    else if (command == "LS" || command == "LIST")
    {
        isCommandFound = true;
        return cmdList(argumentList);
    }
    else if (command == "STATE" || command == "LOADSTATE")
    {
        isCommandFound = true;
        return cmdLoadState(argumentList);
    }
    else if (command == "SAVE" || command == "SAVESTATE")
    {
        isCommandFound = true;
        return cmdSaveCurrentState();
    }
    else if (command == "RUN" || command == "RUNMODELS")
    {
        isCommandFound = true;
        return cmdRunModels(argumentList);
    }
    else if (command == "THREAD" || command == "SETTHREADNR")
    {
        isCommandFound = true;
        return cmdSetThreadsNr(argumentList);
    }

    return CRIT3D_INVALID_COMMAND;
}


int Crit3DProject::printCriteria3DVersion()
{
    std::cout << "CRITERIA3D " << CRITERIA3D_VERSION << std::endl;
    std::cout << std::endl;

    return CRIT3D_OK;
}


int Crit3DProject::cmdOpenCriteria3DProject(const QList<QString> &argumentList)
{
    if (argumentList.size() < 2)
    {
        errorString = "Missing project file name";
        return CRIT3D_INVALID_COMMAND;
    }

    // set fileName and projectFolder
    QString filename = argumentList.at(1);
    QString filePath = getFilePath(filename);

    QString projectFolder = "";
    if (filePath.isEmpty())
    {
        if (filename.left(filename.length()-4) == ".ini")
            projectFolder = filename.left(filename.length()-4) + "/";
        else
        {
            projectFolder = filename + "/";
            filename += ".ini";
        }
    }

    projectFolder = PATH_PROJECT + projectFolder;
    QString projectName = getCompleteFileName(filename, projectFolder);

    if (! loadCriteria3DProject(projectName))
        return CRIT3D_ERROR;

    return CRIT3D_OK;
}


int Crit3DProject::cmdList(const QList<QString> &argumentList)
{
    QString typeStr;
    if (argumentList.size() >= 2)
    {
        typeStr = argumentList.at(1);
    }

    if (typeStr != "proj" && typeStr != "projects" && typeStr != "states")
    {
        std::cout << "Usage: list [type]" << std::endl;
        std::cout << "type:" << std::endl;
        std::cout << "projects" << std::endl;
        std::cout << "states" << std::endl;
        std::cout << std::endl;
        return CRIT3D_OK;
    }

    QList<QString> list;
    if (typeStr == "proj" || typeStr == "projects")
    {
        if (! getProjectList(list))
            return CRIT3D_ERROR;

        std::cout << "Available projects:" << std::endl;
    }
    else if (typeStr == "states")
    {
        if (getProjectName() == "default")
        {
            errorString = "Open a Project before.";
            return CRIT3D_ERROR;
        }

        if (! getAllSavedState(list))
            return CRIT3D_ERROR;

        std::cout << "Available states:" << std::endl;
    }

    for (int i = 0; i < list.size(); i++)
    {
        std::cout << list[i].toStdString() << std::endl;
    }
    std::cout << std::endl;

    return CRIT3D_OK;
}


int Crit3DProject::cmdLoadState(const QList<QString> &argumentList)
{
    if (argumentList.size() < 2)
    {
        std::cout << "Usage: LoadState <YYYYMMDD_Hhh> | [LAST]" << std::endl;
        std::cout << "Example: LoadState 20230516_H23" << std::endl;
        return CRIT3D_OK;
    }

    QString stateStr;
    if (argumentList.at(1).toUpper() == "LAST")
    {
        QList<QString> list;
        if (! getAllSavedState(list))
            return CRIT3D_ERROR;

        stateStr = list.last();
    }
    else
    {
        stateStr = argumentList.at(1);
    }

    QString statePath = getProjectPath() + PATH_STATES + stateStr;
    if (! loadModelState(statePath))
    {
        std::cout << "Usage: LoadState <YYYYMMDD-Hhh> | [LAST]" << std::endl;
        return CRIT3D_ERROR;
    }

    return CRIT3D_OK;
}


int Crit3DProject::cmdSaveCurrentState()
{
    QString dirName;
    if (! saveModelsState(dirName))
        return CRIT3D_ERROR;

    std::cout << "State successfully saved: " << dirName.toStdString() << std::endl;

    return CRIT3D_OK;
}



void usage_cmdRunModels()
{
    std::cout << "Usage: RunModels <YYYY-MM-DD> <HH> | [ONE_HOUR]|[SIX_HOURS]|[ONE_DAY]|[ONE_WEEK]|[ONE_MONTH]" << std::endl;
}

int Crit3DProject::cmdRunModels(const QList<QString> &argumentList)
{
    if (argumentList.size() < 2)
    {
        usage_cmdRunModels();
        return CRIT3D_OK;
    }

    // first time: next hour
    QDateTime firstTime = getCurrentTime();
    firstTime = firstTime.addSecs(HOUR_SECONDS);

    QDateTime lastTime = getCurrentTime();
    if (argumentList.at(1).toUpper() == "ONE_HOUR")
    {
        lastTime = lastTime.addSecs(HOUR_SECONDS);
    }
    else if (argumentList.at(1).toUpper() == "SIX_HOURS")
    {
        lastTime = lastTime.addSecs(HOUR_SECONDS * 6);
    }
    else if (argumentList.at(1).toUpper() == "ONE_DAY")
    {
        lastTime = lastTime.addDays(1);
    }
    else if (argumentList.at(1).toUpper() == "ONE_WEEK")
    {
        lastTime = lastTime.addDays(7);
    }
    else if (argumentList.at(1).toUpper() == "ONE_MONTH")
    {
        lastTime = lastTime.addMonths(1);
    }
    else if (argumentList.size() >= 3)
    {
        QString dateStr, hourStr;
        dateStr = argumentList.at(1);
        hourStr = argumentList.at(2);

        int lastHour = hourStr.toInt();
        if ((lastHour < 0) || (lastHour > 23))
        {
            std::cout << "Wrong hour! 00-23 are allowed." << std::endl;
            usage_cmdRunModels();
            return CRIT3D_OK;
        }

        lastTime.setDate(QDate::fromString(dateStr, "yyyy-MM-dd"));
        lastTime.setTime(QTime(lastHour, 0, 0, 0));
        if (! lastTime.isValid())
        {
            std::cout << "Wrong time parameters!" << std::endl;
            usage_cmdRunModels();
            return CRIT3D_OK;
        }
    }
    else
    {
        std::cout << "Wrong time parameters!" << std::endl;
        usage_cmdRunModels();
        return CRIT3D_OK;
    }

    // run models
    if (! startModels(firstTime, lastTime))
        return CRIT3D_ERROR;

    return CRIT3D_OK;
}


// zero or negative number to set maximum available
int Crit3DProject::cmdSetThreadsNr(const QList<QString> &argumentList)
{
    int nr = 0;
    if (argumentList.size() >= 2)
		nr = argumentList.at(1).toInt();

    auto threadNr = soilFluxes3D::setThreadsNumber(nr);
	
    waterFluxesParameters.numberOfThreads = threadNr;
    std::cout << "Number of threads: " << threadNr << std::endl;
    std::cout << std::endl;

    return CRIT3D_OK;
}

