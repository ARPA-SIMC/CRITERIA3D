/*!
    \copyright 2026 Fausto Tomei, Gabriele Antolini,
    Alberto Pistocchi, Marco Bittelli, Antonio Volta, Laura Costantini, Caterina Toscano

    This file is part of CRITERIA3D.
    CRITERIA3D has been developed under contract issued by A.R.P.A. Emilia-Romagna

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

#include <stdlib.h>
#include <math.h>
#include <algorithm>
#include <limits>

#include "commonConstants.h"
#include "basicMath.h"
#include "furtherMathFunctions.h"
#include "statistics.h"
#include "meteoPoint.h"
#include "gis.h"
#include "spatialControl.h"
#include "interpolationPoint.h"
#include "interpolation.h"
#include "interpolationSettings.h"
#include "meteo.h"


using namespace std;

float getMinHeight(const std::vector<Crit3DInterpolationDataPoint> &myPoints, bool useLapseRateCode)
{
    double zMin = NODATA;

    for (unsigned i = 0; i < myPoints.size(); i++)
        if (! isEqual(myPoints[i].point->z, NODATA) && myPoints[i].isActive
            && checkLapseRateCode(myPoints[i].lapseRateCode, useLapseRateCode, true) )
            if (isEqual(zMin, NODATA) || myPoints[i].point->z < zMin)
                zMin = myPoints[i].point->z;

    return float(zMin);
}

float getMaxHeight(const std::vector<Crit3DInterpolationDataPoint> &myPoints, bool useLapseRateCode)
{
    double zMax;
    zMax = NODATA;

    for (unsigned i = 0; i < myPoints.size(); i++)
        if (! isEqual(myPoints[i].point->z, NODATA) && myPoints[i].isActive
            && checkLapseRateCode(myPoints[i].lapseRateCode, useLapseRateCode, true) )
            if (isEqual(zMax, NODATA) || (myPoints[i]).point->z > zMax)
                zMax = myPoints[i].point->z;

    return float(zMax);
}

float getZmin(const std::vector<Crit3DInterpolationDataPoint> &myPoints)
{
    double minZ = NODATA;

    for (unsigned i = 0; i < myPoints.size(); i++)
    {
        if (! isEqual(myPoints[i].point->z, NODATA) && myPoints[i].isActive)
            if (isEqual(minZ, NODATA) || myPoints[i].point->z < minZ)
                minZ = myPoints[i].point->z;
    }

    return float(minZ);
}

float getZmax(const std::vector<Crit3DInterpolationDataPoint> &myPoints)
{
    double maxZ = NODATA;

    for (unsigned i = 0; i < myPoints.size(); i++)
    {
        if (! isEqual(myPoints[i].point->z, NODATA) && myPoints[i].isActive)
            if (isEqual(maxZ, NODATA) || myPoints[i].point->z > maxZ)
                maxZ = myPoints[i].point->z;
    }

    return float(maxZ);
}


float getProxyMaxValue(const std::vector<Crit3DInterpolationDataPoint> &myPoints, unsigned pos)
{
    float maxValue = NODATA;

    for (unsigned i = 0; i < myPoints.size(); i++)
        if (myPoints[i].getProxyValue(pos) != NODATA)
            if (isEqual(maxValue, NODATA) || myPoints[i].getProxyValue(pos) > maxValue)
                maxValue = myPoints[i].getProxyValue(pos);

    return maxValue;
}

float getProxyMinValue(const std::vector<Crit3DInterpolationDataPoint> &myPoints, unsigned pos)
{
    float minValue = NODATA;

    for (unsigned i = 0; i < myPoints.size(); i++)
        if (myPoints[i].getProxyValue(pos) != NODATA)
            if (isEqual(minValue, NODATA) || myPoints[i].getProxyValue(pos) < minValue)
                minValue = myPoints[i].getProxyValue(pos);

    return minValue;
}


// return number of sorted valid points
unsigned sortPointsByDistance(unsigned maxNrPoints, const std::vector<Crit3DInterpolationDataPoint> &pointList,
                              const std::vector<float> &distances,
                              std::vector<Crit3DInterpolationDataPoint> &outputPointList,
                              std::vector<float> &outputDistances)
{
    outputPointList.clear();
    outputDistances.clear();

    if (pointList.empty())
        return 0;

    // initializes the indices list
    std::vector<int> indices;
    indices.reserve(pointList.size());
    for (int i = 0; i < (int)pointList.size(); ++i)
    {
        if (! isEqual(distances[i], 0) && ! isEqual(distances[i], NODATA))
            indices.push_back(i);
    }

    if (indices.empty())
        return 0;

    // sort the indices based on distances
    std::sort(indices.begin(), indices.end(), [&distances](int i1, int i2)
            { return distances[i1] < distances[i2]; });

    // saves the sorted points
    int nrOut = std::min(maxNrPoints, unsigned(indices.size()));
    outputPointList.reserve(nrOut);
    outputDistances.reserve(nrOut);

    for (int i = 0; i < nrOut; ++i)
    {
        outputPointList.push_back(pointList[indices[i]]);
        outputDistances.push_back(distances[indices[i]]);
    }

    return unsigned(outputPointList.size());
}


void computeDistances(meteoVariable myVar, const std::vector<Crit3DInterpolationDataPoint> &myPoints,
                      const Crit3DInterpolationSettings &interpolationSettings,
                      float x, float y, float z, bool excludeSupplemental, std::vector<float> &distances)
{
    const std::size_t nrPoints = myPoints.size();
    distances.resize(nrPoints);

    const bool useLapseRateCode = interpolationSettings.getUseLapseRateCode();
    const double kh = interpolationSettings.getTopoDist_Kh();
    const bool useTopoDist = interpolationSettings.getUseTD() && getUseTdVar(myVar) && !isEqual(kh, 0.0);
    const gis::Crit3DRasterGrid* currentDEM = useTopoDist ? interpolationSettings.getCurrentDEM() : nullptr;
    const bool hasValidZ = !isEqual(z, NODATA);

    for (std::size_t i = 0; i < nrPoints; ++i)
    {
        if (myPoints[i].point == nullptr
            || (excludeSupplemental && !checkLapseRateCode(myPoints[i].lapseRateCode, useLapseRateCode, false)))
        {
            distances[i] = 0.f;
            continue;
        }

        const float ptX = float(myPoints[i].point->utm.x);
        const float ptY = float(myPoints[i].point->utm.y);
        float dist = gis::computeDistance(x, y, ptX, ptY);

        // topographic distance (skipped for coincident points)
        if (dist > 0.f && useTopoDist)
        {
            float topoDistance = NODATA;
            const gis::Crit3DRasterGrid* tdMap = myPoints[i].topographicDistanceMap;
            if (tdMap != nullptr && !gis::isOutOfGridXY(x, y, tdMap->header))
            {
                int row, col;
                gis::getRowColFromXY(tdMap->header, x, y, &row, &col);
                topoDistance = tdMap->value[row][col];
            }

            if (isEqual(topoDistance, NODATA) && currentDEM != nullptr && hasValidZ && !isEqual(myPoints[i].point->z, NODATA))
            {
                topoDistance = gis::topographicDistance(x, y, z, ptX, ptY,
                                                        float(myPoints[i].point->z), dist, *currentDEM);
            }

            if (!isEqual(topoDistance, NODATA))
            {
                dist += float(kh * topoDistance);
            }
        }

        distances[i] = dist;
    }
}


std::vector<float> computeDistances_old(meteoVariable myVar, const std::vector <Crit3DInterpolationDataPoint> &myPoints,
                                    const Crit3DInterpolationSettings &interpolationSettings,
                                    float x, float y, float z, bool excludeSupplemental)
{
    std::vector<float> distance;
    distance.resize(myPoints.size());

    for (std::size_t i = 0; i < myPoints.size() ; i++)
    {
        if (excludeSupplemental && ! checkLapseRateCode(myPoints[i].lapseRateCode, interpolationSettings.getUseLapseRateCode(), false))
        {
            distance[i] = 0;
        }
        else
        {
            distance[i] = gis::computeDistance(x, y, float(myPoints[i].point->utm.x), float(myPoints[i].point->utm.y));

            // topographic distance (skipped for coincident points)
            if (distance[i] > 0 && interpolationSettings.getUseTD() && getUseTdVar(myVar))
            {
                float topoDistance = 0.;
                double kh = interpolationSettings.getTopoDist_Kh();
                if (kh != 0)
                {
                    topoDistance = NODATA;
                    if (myPoints[i].topographicDistanceMap != nullptr)
                    {
                        if (! gis::isOutOfGridXY(x, y, myPoints[i].topographicDistanceMap->header))
                        {
                            int row, col;
                            gis::getRowColFromXY(myPoints[i].topographicDistanceMap->header, x, y, &row, &col);
                            topoDistance = myPoints[i].topographicDistanceMap->value[row][col];
                        }
                    }

                    if (isEqual(topoDistance, NODATA))
                        topoDistance = gis::topographicDistance(x, y, float(z), myPoints[i].point->utm.x,
                                                           myPoints[i].point->utm.y,
                                                           float(myPoints[i].point->z), distance[i],
                                                           *(interpolationSettings.getCurrentDEM()));
                }

                distance[i] += float(kh * topoDistance);
            }
        }
    }

    return distance;
}


bool neighbourhoodVariability(meteoVariable myVar, std::vector<Crit3DInterpolationDataPoint> &interpolationPoints,
                              const Crit3DInterpolationSettings &interpolationSettings, float x, float y, float z, int maxNrPoints,
                              float &devSt, float &avgDeltaZ, float &minDistance)
{
    vector <Crit3DInterpolationDataPoint> validPoints;
    vector <float> validDistances;

    thread_local std::vector<float> distances;
    computeDistances(myVar, interpolationPoints, interpolationSettings, x, y, z, true, distances);

    int nrValidPoints = sortPointsByDistance(maxNrPoints, interpolationPoints, distances, validPoints, validDistances);

    if (nrValidPoints <= 1)
        return false;

    std::vector<float> dataNeighborhood(nrValidPoints);
    for (int i=0; i < nrValidPoints; i++)
    {
        dataNeighborhood[i] = validPoints[i].value;
    }

    minDistance = validDistances[0];
    devSt = statistics::standardDeviation(dataNeighborhood, nrValidPoints);

    if (z != NODATA)
    {
        vector <float> deltaZ;

        for (int i=0; i < nrValidPoints; i++)
        {
            if (! isEqual(validPoints[i].point->z, NODATA))
            {
                deltaZ.push_back(float(fabs(validPoints[i].point->z - z)));
            }
        }

        avgDeltaZ = statistics::mean(deltaZ);
    }
    else
    {
        avgDeltaZ = NODATA;
    }

    return true;
}


bool regressionSimple(std::vector <Crit3DInterpolationDataPoint> &myPoints, Crit3DInterpolationSettings &interpolationSettings,
                      unsigned proxyPosition, bool isZeroIntercept, float* myCoeff, float* myIntercept, float* myR2)
{
    vector <float> myValues, myZ;

    *myCoeff = NODATA;
    *myIntercept = NODATA;
    *myR2 = NODATA;

    for (size_t i = 0; i < myPoints.size(); i++)
    {
        const auto &myPoint = myPoints[i];

        if (myPoint.isActive && ! isEqual(myPoint.value, NODATA))
        {
            if (proxyPosition != interpolationSettings.getIndexHeight() || checkLapseRateCode(myPoint.lapseRateCode, interpolationSettings.getUseLapseRateCode(), true))
            {
                const float myProxyValue = myPoint.getProxyValue(proxyPosition);
                if (! isEqual(myProxyValue, NODATA))
                {
                    myValues.push_back(myPoint.value);
                    myZ.push_back(myProxyValue);
                }
            }
        }
    }

    if (myValues.size() < MIN_REGRESSION_POINTS)
        return false;

    statistics::linearRegression((float*)(myZ.data()), (float*)(myValues.data()), (long)(myZ.size()), isZeroIntercept,
                                 myIntercept, myCoeff, myR2);
    return true;
}


bool regressionGeneric(std::vector <Crit3DInterpolationDataPoint> &myPoints, Crit3DInterpolationSettings &interpolationSettings,
                       int proxyPos, bool isZeroIntercept)
{
    float q, m, r2;

    if (! regressionSimple(myPoints, interpolationSettings, proxyPos, isZeroIntercept, &m, &q, &r2))
        return false;

    Crit3DProxy* myProxy = interpolationSettings.getProxy(proxyPos);
    myProxy->setRegressionSlope(m);
    myProxy->setRegressionIntercept(q);
    myProxy->setRegressionR2(r2);
    myProxy->setLapseRateT0(q);

    // clean inversion (only thermal variables)
    myProxy->setInversionIsSignificative(false);
    myProxy->setInversionLapseRate(NODATA);

    return (r2 >= interpolationSettings.getMinRegressionR2());
}


bool regressionSimpleT(std::vector <Crit3DInterpolationDataPoint> &myPoints, Crit3DInterpolationSettings &interpolationSettings, Crit3DClimateParameters* myClimate,
                       Crit3DTime myTime, meteoVariable myVar, unsigned orogProxyPos)
{
    float slope, t0, r2;

    Crit3DProxy* myProxyOrog = interpolationSettings.getProxy(orogProxyPos);
    myProxyOrog->initializeOrography();

    if (! regressionSimple(myPoints, interpolationSettings, orogProxyPos, false, &slope, &t0, &r2))
        return false;

    if (r2 < interpolationSettings.getMinRegressionR2())
        return false;

    myProxyOrog->setRegressionSlope(slope);
    myProxyOrog->setLapseRateT0(t0);
    myProxyOrog->setRegressionR2(r2);

    // only pre-inversion data
    if (slope > 0 && myVar != elaborationVar)
    {
        myProxyOrog->setInversionLapseRate(slope);

        float maxZ = std::min(getMaxHeight(myPoints, interpolationSettings.getUseLapseRateCode()), interpolationSettings.getMaxHeightInversion());
        myProxyOrog->setLapseRateT1(t0 + slope * maxZ);
        myProxyOrog->setLapseRateH1(maxZ);
        myProxyOrog->setRegressionSlope(myClimate->getClimateLapseRate(myVar, myTime));
        myProxyOrog->setInversionIsSignificative(true);
    }
    else
    {
        myProxyOrog->setInversionIsSignificative(false);
        myProxyOrog->setInversionLapseRate(NODATA);
    }

    return true;
}


float findHeightIntervalAvgValue(bool useLapseRateCode, std::vector <Crit3DInterpolationDataPoint> &myPoints,
                                 float heightInf, float heightSup, float maxPointsZ)
{
    float myValue, mySum, nValues;

    mySum = 0.;
    nValues = 0;

    for (long i = 0; i < long(myPoints.size()); i++)
        if (! isEqual(myPoints[i].point->z, NODATA) && myPoints[i].isActive && checkLapseRateCode(myPoints[i].lapseRateCode, useLapseRateCode, true))
            if (myPoints[i].point->z >= heightInf && myPoints[i].point->z <= heightSup)
            {
                myValue = (myPoints[i]).value;
                if (myValue != NODATA)
                {
                    mySum += myValue;
                    nValues ++;
                }
            }

    if (nValues > 1 || (nValues > 0 && heightSup >= maxPointsZ))
        return (mySum / nValues);
    else
        return NODATA;
}


/*! wrapper of statistics::linearRegression()
 *  when the fit is undefined linearRegression returns slope and intercept = NODATA with r2 = 0:
 *  here they are set to 0 and false is returned,
 *  so that NODATA never ends up in the proxy parameters */
static bool safeLinearRegression(const std::vector<float> &x, const std::vector<float> &y, float* q, float* m, float* r2)
{
    const size_t n = std::min(x.size(), y.size());

    // minimum three data
    if (n < 3)
    {
        *q = 0.f;
        *m = 0.f;
        *r2 = 0.f;
        return false;
    }

    statistics::linearRegression(x, y, long(n), false, q, m, r2);

    if (isEqual(*m, NODATA) || isEqual(*q, NODATA) || isEqual(*r2, NODATA))
    {
        *q = 0.f;
        *m = 0.f;
        *r2 = 0.f;
        return false;
    }

    return true;
}


static bool regressionOrographyT(std::vector<Crit3DInterpolationDataPoint> &myPoints,
                                 Crit3DInterpolationSettings &interpolationSettings,
                                 Crit3DClimateParameters* myClimate,
                                 const Crit3DTime& myTime, meteoVariable myVar,
                                 int orogProxyPos, bool climateExists)
{
    constexpr float minInversionAltitude = 40.f;        // [m]
    constexpr float DELTAZ_INI = 80.f;                  // [m]
    constexpr float MIN_INVERSION_SLOPE = 0.001f;       // [C m-1]
    constexpr float HIGH_SIGNIFICANCE_R2 = 0.5f;
    constexpr float MAX_EXP_RATIO = 5.f;

    Crit3DProxy* myProxyOrog = interpolationSettings.getProxy(orogProxyPos);
    if (myProxyOrog == nullptr)
        return false;

    const float maxHeightInv = interpolationSettings.getMaxHeightInversion();
    const float mySignificativeR2 = std::max(interpolationSettings.getMinRegressionR2(), 0.2f);
    const float mySignificativeR2Inv = std::max(interpolationSettings.getMinRegressionR2(), 0.1f);
    const bool useLapseRateCode = interpolationSettings.getUseLapseRateCode();

    /*! initialize */
    myProxyOrog->initializeOrography();

    const float climateLapseRate = (climateExists && myClimate != nullptr)
                                       ? myClimate->getClimateLapseRate(myVar, myTime)
                                       : 0.f;
    myProxyOrog->setRegressionSlope(climateLapseRate);

    const float maxPointsZ = getMaxHeight(myPoints, useLapseRateCode);
    float heightInf = getMinHeight(myPoints, useLapseRateCode);

    /*! not enough data to define a curve (use climate) */
    if (isEqual(maxPointsZ, heightInf) || (myPoints.size() < MIN_REGRESSION_POINTS))
        return true;

    /*! find intervals averages */
    std::vector<float> myIntervalsHeight;
    std::vector<float> myIntervalsValues;

    float heightSup = heightInf;
    float deltaZ = DELTAZ_INI;
    while (heightSup <= maxPointsZ)
    {
        float myAvg = NODATA;
        while (isEqual(myAvg, NODATA) && heightSup <= maxPointsZ)
        {
            heightSup += deltaZ;
            myAvg = findHeightIntervalAvgValue(useLapseRateCode, myPoints, heightInf, heightSup, maxPointsZ);
        }

        // no valid data above this height: stop searching
        if (isEqual(myAvg, NODATA))
            break;

        myIntervalsHeight.push_back((std::min(heightSup, maxPointsZ) + heightInf) * 0.5f);
        myIntervalsValues.push_back(myAvg);

        if (maxHeightInv > 0.f)
            deltaZ = DELTAZ_INI * expf(std::min(heightInf / maxHeightInv, MAX_EXP_RATIO));

        heightInf = heightSup;
    }

    /*! not enough valid intervals to define a curve (use climate) */
    if (myIntervalsValues.empty())
        return true;

    /*! find inversion height */
    myProxyOrog->setLapseRateT1(myIntervalsValues[0]);
    myProxyOrog->setLapseRateH1(myIntervalsHeight[0]);
    for (size_t i = 1; i < myIntervalsValues.size(); i++)
    {
        if (myIntervalsHeight[i] <= maxHeightInv
            && (myIntervalsValues[i] >= myProxyOrog->getLapseRateT1())
            && (myIntervalsValues[i] > (myIntervalsValues[0] + MIN_INVERSION_SLOPE * (myIntervalsHeight[i] - myIntervalsHeight[0]))))
        {
            myProxyOrog->setLapseRateH1(myIntervalsHeight[i]);
            myProxyOrog->setLapseRateT1(myIntervalsValues[i]);
            myProxyOrog->setInversionIsSignificative(true);
        }
    }

    /*! no inversion: try regression with all data */
    if (! myProxyOrog->getInversionIsSignificative())
        return regressionGeneric(myPoints, interpolationSettings, orogProxyPos, false);

    /*! create vectors below and above inversion */
    std::vector<float> myData1, myData2;
    std::vector<float> myHeights1, myHeights2;
    myData1.reserve(myPoints.size());
    myHeights1.reserve(myPoints.size());
    myData2.reserve(myPoints.size());
    myHeights2.reserve(myPoints.size());

    for (size_t i = 0; i < myPoints.size(); i++)
    {
        if (myPoints[i].point != nullptr
            && ! isEqual(myPoints[i].point->z, NODATA)
            && checkLapseRateCode(myPoints[i].lapseRateCode, useLapseRateCode, true))
        {
            const float z = float(myPoints[i].point->z);
            if (z <= myProxyOrog->getLapseRateH1())
            {
                myData1.push_back(myPoints[i].value);
                myHeights1.push_back(z);
            }
            else
            {
                myData2.push_back(myPoints[i].value);
                myHeights2.push_back(z);
            }
        }
    }

    /*! create vectors of height intervals below and above inversion */
    std::vector<float> myIntervalsHeight1, myIntervalsHeight2;
    std::vector<float> myIntervalsValues1, myIntervalsValues2;
    for (size_t i = 0; i < myIntervalsValues.size(); i++)
    {
        if (myIntervalsHeight[i] <= myProxyOrog->getLapseRateH1())
        {
            myIntervalsValues1.push_back(myIntervalsValues[i]);
            myIntervalsHeight1.push_back(myIntervalsHeight[i]);
        }
        else
        {
            myIntervalsValues2.push_back(myIntervalsValues[i]);
            myIntervalsHeight2.push_back(myIntervalsHeight[i]);
        }
    }

    float m = 0.f, q = 0.f, r2 = 0.f;

    /*! only positive lapse rate */
    if (myIntervalsValues1.size() == myIntervalsValues.size())
    {
        if (! regressionSimple(myPoints, interpolationSettings, orogProxyPos, false, &m, &q, &r2))
            return false;

        if (r2 >= mySignificativeR2 && m > 0.f)
        {
            myProxyOrog->setInversionLapseRate(m);
            myProxyOrog->setRegressionR2(r2);
            myProxyOrog->setLapseRateT0(q);
            myProxyOrog->setLapseRateT1(q + m * myProxyOrog->getLapseRateH1());
        }
        else
        {
            safeLinearRegression(myIntervalsHeight1, myIntervalsValues1, &q, &m, &r2);
            myProxyOrog->setRegressionR2(NODATA);

            if (r2 >= mySignificativeR2 && m > 0.f)
            {
                myProxyOrog->setLapseRateT0(q);
                myProxyOrog->setInversionLapseRate(m);
                myProxyOrog->setLapseRateT1(q + m * myProxyOrog->getLapseRateH1());
            }
            else
            {
                myProxyOrog->setInversionLapseRate(0.f);
                myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
                myProxyOrog->setLapseRateT1(myIntervalsValues[0]);
            }
        }
        return true;
    }

    /*! check inversion significance */
    float q1 = 0.f, m1 = 0.f, r2_values = 0.f;
    safeLinearRegression(myHeights1, myData1, &q1, &m1, &r2_values);
    if (m1 <= 0.f)
        r2_values = 0.f;        // inversion lapse rate can't be negative

    float q_int1 = 0.f, m_int1 = 0.f, r2_intervals = 0.f;
    safeLinearRegression(myIntervalsHeight1, myIntervalsValues1, &q_int1, &m_int1, &r2_intervals);
    if (m_int1 <= 0.f)
        r2_intervals = 0.f;     // inversion lapse rate can't be negative

    float q2 = 0.f, m2 = 0.f, r22 = 0.f;

    /*! inversion is not significant neither with data nor with intervals */
    if (r2_values < mySignificativeR2Inv && r2_intervals < mySignificativeR2Inv)
    {
        if (! regressionSimple(myPoints, interpolationSettings, orogProxyPos, false, &m, &q, &r2))
            return false;

        /*! case 0: regression with all data highly significant */
        if (r2 >= HIGH_SIGNIFICANCE_R2)
        {
            myProxyOrog->setInversionIsSignificative(false);
            myProxyOrog->setLapseRateH1(NODATA);
            myProxyOrog->setInversionLapseRate(NODATA);
            myProxyOrog->setLapseRateT1(NODATA);
            myProxyOrog->setRegressionR2(r2);
            if (m > 0.f)
            {
                myProxyOrog->setRegressionSlope(0.f);
                myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
            }
            else
            {
                myProxyOrog->setRegressionSlope(m);
                myProxyOrog->setLapseRateT0(q);
            }
            return true;
        }

        /*! case 1: analysis only above inversion, flat lapse rate below */
        myProxyOrog->setInversionLapseRate(0.f);
        if (myData2.size() >= MIN_REGRESSION_POINTS)
        {
            safeLinearRegression(myHeights2, myData2, &q2, &m2, &r22);

            if (r22 >= mySignificativeR2)
            {
                myProxyOrog->setRegressionSlope(std::min(m2, 0.f));
                myProxyOrog->setLapseRateT0(q2 + m2 * myProxyOrog->getLapseRateH1());
                myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT0());
                myProxyOrog->setRegressionR2(r22);
                return true;
            }
            else
            {
                safeLinearRegression(myIntervalsHeight2, myIntervalsValues2, &q2, &m2, &r22);
                if (r22 >= mySignificativeR2)
                {
                    myProxyOrog->setRegressionSlope(std::min(m2, 0.f));
                    myProxyOrog->setLapseRateT0(q2 + m2 * myProxyOrog->getLapseRateH1());
                    myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT0());
                    myProxyOrog->setRegressionR2(r22);
                    return true;
                }
            }
        }

        myProxyOrog->setInversionIsSignificative(false);
        myProxyOrog->setLapseRateH1(NODATA);
        myProxyOrog->setInversionLapseRate(NODATA);
        myProxyOrog->setLapseRateT1(NODATA);

        /*! case 2: regression with all data */
        if (r2 >= mySignificativeR2)
        {
            if (m > 0.f)
            {
                myProxyOrog->setRegressionSlope(0.f);
                myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
            }
            else
            {
                myProxyOrog->setRegressionSlope(m);
                myProxyOrog->setLapseRateT0(q);
            }
            myProxyOrog->setRegressionR2(r2);
            return true;
        }
        else
        {
            myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
            myProxyOrog->setRegressionR2(NODATA);
            if (m > 0.f)
                myProxyOrog->setRegressionSlope(0.f);
            else
                myProxyOrog->setRegressionSlope(climateLapseRate);

            return true;
        }
    }

    /*! significance analysis (at least one between r2_values and r2_intervals is significant) */
    safeLinearRegression(myHeights2, myData2, &q2, &m2, &r22);

    auto clampInversionToMaxHeight = [&]()
    {
        if (myProxyOrog->getLapseRateH1() > maxHeightInv)
        {
            myProxyOrog->setLapseRateT1(
                myProxyOrog->getLapseRateT1()
                - (myProxyOrog->getLapseRateH1() - maxHeightInv) * myProxyOrog->getRegressionSlope());
            myProxyOrog->setLapseRateH1(maxHeightInv);

            if (myProxyOrog->getLapseRateH1() > myProxyOrog->getLapseRateH0())
            {
                myProxyOrog->setInversionLapseRate(
                    (myProxyOrog->getLapseRateT1() - myProxyOrog->getLapseRateT0())
                    / (myProxyOrog->getLapseRateH1() - myProxyOrog->getLapseRateH0()));
            }
        }
    };

    float x = NODATA, y = NODATA;

    if (r2_values >= mySignificativeR2Inv && r22 >= mySignificativeR2)
    {
        if (m2 > 0.f)       // lapse rate above inversion can't be positive
        {
            m2 = 0.f;
            q2 = myProxyOrog->getLapseRateT1();
        }

        if (findLinesIntersectionAboveThreshold(q1, m1, q2, m2, minInversionAltitude, &x, &y))
        {
            myProxyOrog->setRegressionR2(r22);
            myProxyOrog->setLapseRateT0(q1);
            myProxyOrog->setLapseRateT1(y);
            myProxyOrog->setInversionLapseRate(m1);
            myProxyOrog->setRegressionSlope(m2);
            myProxyOrog->setLapseRateH1(x);
            clampInversionToMaxHeight();
            return true;
        }
    }
    else if (r2_values < mySignificativeR2Inv && r22 >= mySignificativeR2)
    {
        // here r2_intervals >= mySignificativeR2Inv and m_int1 > 0 are guaranteed
        if (m2 > 0.f)       // lapse rate above inversion can't be positive
        {
            m2 = 0.f;
            q2 = myProxyOrog->getLapseRateT1();
        }

        if (findLinesIntersectionAboveThreshold(q_int1, m_int1, q2, m2, minInversionAltitude, &x, &y))
        {
            myProxyOrog->setRegressionR2(r22);
            myProxyOrog->setRegressionSlope(m2);
            myProxyOrog->setLapseRateH1(x);
            myProxyOrog->setLapseRateT0(q_int1);
            myProxyOrog->setLapseRateT1(y);
            myProxyOrog->setInversionLapseRate(m_int1);
            clampInversionToMaxHeight();
            return true;
        }
    }
    else if (r2_values >= mySignificativeR2Inv && r22 < mySignificativeR2)
    {
        safeLinearRegression(myIntervalsHeight2, myIntervalsValues2, &q, &m, &r2);
        if (r2 >= mySignificativeR2)
        {
            if (m > 0.f)    // lapse rate above inversion can't be positive
            {
                m = 0.f;
                q = myIntervalsValues2[0];      // avg temperature of first interval after inversion
            }

            if (findLinesIntersectionAboveThreshold(q1, m1, q, m, minInversionAltitude, &x, &y))
            {
                myProxyOrog->setLapseRateT0(q1);
                myProxyOrog->setInversionLapseRate(m1);
                myProxyOrog->setRegressionSlope(m);
                myProxyOrog->setRegressionR2(r2);
                myProxyOrog->setLapseRateH1(x);
                myProxyOrog->setLapseRateT1(y);
                clampInversionToMaxHeight();
                return true;
            }
        }
        else
        {
            const float q_clim = myProxyOrog->getLapseRateT1() - climateLapseRate * myProxyOrog->getLapseRateH1();
            if (findLinesIntersectionAboveThreshold(q1, m1, q_clim, climateLapseRate, minInversionAltitude, &x, &y))
            {
                myProxyOrog->setLapseRateT0(q1);
                myProxyOrog->setInversionLapseRate(m1);
                myProxyOrog->setRegressionSlope(climateLapseRate);
                myProxyOrog->setRegressionR2(NODATA);
                myProxyOrog->setLapseRateH1(x);
                myProxyOrog->setLapseRateT1(y);
                clampInversionToMaxHeight();
                return true;
            }
        }
    }
    else if (r2_values < mySignificativeR2Inv && r22 < mySignificativeR2)
    {
        // here r2_intervals >= mySignificativeR2Inv and m_int1 > 0 are guaranteed
        safeLinearRegression(myIntervalsHeight2, myIntervalsValues2, &q, &m, &r2);

        if (r2 >= mySignificativeR2)
        {
            if (m > 0.f)    // lapse rate above inversion can't be positive
            {
                m = 0.f;
                q = myIntervalsValues2[0];      // avg temperature of first interval after inversion
            }

            if (findLinesIntersectionAboveThreshold(q_int1, m_int1, q, m, minInversionAltitude, &x, &y))
            {
                myProxyOrog->setLapseRateT0(q_int1);
                myProxyOrog->setInversionLapseRate(m_int1);
                myProxyOrog->setRegressionSlope(m);
                myProxyOrog->setRegressionR2(r2);
                myProxyOrog->setLapseRateH1(x);
                myProxyOrog->setLapseRateT1(y);
                clampInversionToMaxHeight();
                return true;
            }
        }
        else
        {
            myProxyOrog->setLapseRateT0(q_int1);
            myProxyOrog->setInversionLapseRate(m_int1);
            myProxyOrog->setLapseRateT1(q_int1 + m_int1 * myProxyOrog->getLapseRateH1());
            myProxyOrog->setRegressionSlope(climateLapseRate);
            myProxyOrog->setRegressionR2(NODATA);
            return true;
        }
    }

    myProxyOrog->initializeOrography();
    return regressionGeneric(myPoints, interpolationSettings, orogProxyPos, false);
}


static bool regressionOrographyT_old(std::vector <Crit3DInterpolationDataPoint> &myPoints,
                          Crit3DInterpolationSettings &interpolationSettings, Crit3DClimateParameters* myClimate,
                          const Crit3DTime& myTime, meteoVariable myVar, int orogProxyPos, bool climateExists)
{
    constexpr float minInversionAltitude = 40.f;       // [m]
    constexpr float DELTAZ_INI = 80.f;                 // [m]
    float heightInf, heightSup;
    float myAvg;
    vector <float> myData1, myData2;
    vector <float> myHeights1, myHeights2;
    vector <float> myIntervalsHeight, myIntervalsHeight1, myIntervalsHeight2;
    vector <float> myIntervalsValues, myIntervalsValues1, myIntervalsValues2;
    float m, q, r2;
    float r2_values, r2_intervals;
    float q1, m1, q2, m2, r22;
    float mySignificativeR2, mySignificativeR2Inv;
    float maxPointsZ, deltaZ;
    float climateLapseRate;
    float x,y;
    float maxHeightInv = interpolationSettings.getMaxHeightInversion();

    Crit3DProxy* myProxyOrog = interpolationSettings.getProxy(orogProxyPos);

    mySignificativeR2 = std::max(interpolationSettings.getMinRegressionR2(), float(0.2));
    mySignificativeR2Inv = std::max(interpolationSettings.getMinRegressionR2(), float(0.1));

    /*! initialize */
    myProxyOrog->initializeOrography();

    if (climateExists)
        climateLapseRate = myClimate->getClimateLapseRate(myVar, myTime);
    else
        climateLapseRate = 0.;

    myProxyOrog->setRegressionSlope(climateLapseRate);

    maxPointsZ = getMaxHeight(myPoints, interpolationSettings.getUseLapseRateCode());
    heightInf = getMinHeight(myPoints, interpolationSettings.getUseLapseRateCode());

    /*! not enough data to define a curve (use climate) */
    if (isEqual(maxPointsZ, heightInf) || (myPoints.size() < MIN_REGRESSION_POINTS))
        return true;

    /*! find intervals averages */
    heightSup = heightInf;
    deltaZ = DELTAZ_INI;
    while (heightSup <= maxPointsZ)
    {
        myAvg = NODATA;
        while (isEqual(myAvg, NODATA) && heightSup <= maxPointsZ)
        {
            heightSup = heightSup + deltaZ;
            myAvg = findHeightIntervalAvgValue(interpolationSettings.getUseLapseRateCode(), myPoints, heightInf, heightSup, maxPointsZ);
        }

        // no valid data above this height: stop searching
        if (isEqual(myAvg, NODATA))
            break;

        myIntervalsHeight.push_back((heightSup + heightInf) / float(2.));
        myIntervalsValues.push_back(myAvg);

        if (maxHeightInv > 0)
            deltaZ = DELTAZ_INI * expf(heightInf / maxHeightInv);

        heightInf = heightSup;
    }

    /*! not enough valid intervals to define a curve (use climate) */
    if (myIntervalsValues.empty())
        return true;

    /*! find inversion height */
    myProxyOrog->setLapseRateT1(myIntervalsValues[0]);
    myProxyOrog->setLapseRateH1(myIntervalsHeight[0]);
    for (size_t i = 1; i < myIntervalsValues.size(); i++)
        if (myIntervalsHeight[i] <= maxHeightInv && (myIntervalsValues[i] >= myProxyOrog->getLapseRateT1()) && (myIntervalsValues[i] > (myIntervalsValues[0] + 0.001 * (myIntervalsHeight[i] - myIntervalsHeight[0]))))
        {
            myProxyOrog->setLapseRateH1(myIntervalsHeight[i]);
            myProxyOrog->setLapseRateT1(myIntervalsValues[i]);
            myProxyOrog->setInversionIsSignificative(true);
        }

    /*! no inversion: try regression with all data */
    if (! myProxyOrog->getInversionIsSignificative())
        return (regressionGeneric(myPoints, interpolationSettings, orogProxyPos, false));

    /*! create vectors below and above inversion */
    for (size_t i = 0; i < myPoints.size(); i++)
        if (! isEqual(myPoints[i].point->z, NODATA) && checkLapseRateCode(myPoints[i].lapseRateCode, interpolationSettings.getUseLapseRateCode(), true))
        {
            if (myPoints[i].point->z <= myProxyOrog->getLapseRateH1())
            {
                myData1.push_back(myPoints[i].value);
                myHeights1.push_back(float(myPoints[i].point->z));
            }
            else
            {
                myData2.push_back(myPoints[i].value);
                myHeights2.push_back(float(myPoints[i].point->z));
            }
        }

    /*! create vectors of height intervals below and above inversion */
    for (size_t i = 0; i < myIntervalsValues.size(); i++)
        if (myIntervalsHeight[i] <= myProxyOrog->getLapseRateH1())
        {
            myIntervalsValues1.push_back(myIntervalsValues[i]);
            myIntervalsHeight1.push_back(myIntervalsHeight[i]);
        }
        else
        {
            myIntervalsValues2.push_back(myIntervalsValues[i]);
            myIntervalsHeight2.push_back(myIntervalsHeight[i]);
        }

    /*! only positive lapse rate*/
    if (myProxyOrog->getInversionIsSignificative() && myIntervalsValues1.size() == myIntervalsValues.size())
    {
        if (! regressionSimple(myPoints, interpolationSettings, orogProxyPos, false, &m, &q, &r2))
            return false;

        if (r2 >= mySignificativeR2 && m > 0.f)
        {
            myProxyOrog->setInversionLapseRate(m);
            myProxyOrog->setRegressionR2(r2);
            myProxyOrog->setLapseRateT0(q);
            myProxyOrog->setLapseRateT1(q + m * myProxyOrog->getLapseRateH1());
        }
        else
        {
            safeLinearRegression(myIntervalsHeight1, myIntervalsValues1, &q, &m, &r2);

            myProxyOrog->setRegressionR2(NODATA);

            if (r2 >= mySignificativeR2 && m > 0.f)
            {
                myProxyOrog->setLapseRateT0(q);
                myProxyOrog->setInversionLapseRate(m);
                myProxyOrog->setLapseRateT1(q + m * myProxyOrog->getLapseRateH1());
            }
            else
            {
                myProxyOrog->setInversionLapseRate(0.);
                myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
                myProxyOrog->setLapseRateT1(myIntervalsValues[0]);
            }
        }
        return true;
    }

    /*! check inversion significance */
    safeLinearRegression(myHeights1, myData1, &q1, &m1, &r2_values);
    if (m1 <= 0.f)
        r2_values = 0.f;     // inversion lapserate can't be negative

    safeLinearRegression(myIntervalsHeight1, myIntervalsValues1, &q, &m, &r2_intervals);
    if (m <= 0.f)
        r2_intervals = 0.f;     // inversion lapserate can't be negative

    /*! inversion is not significant with data neither with intervals */
    if (r2_values < mySignificativeR2Inv && r2_intervals < mySignificativeR2Inv)
    {
        if (! regressionSimple(myPoints, interpolationSettings, orogProxyPos, false, &m, &q, &r2))
            return false;

        /*! case 0: regression with all data much significant */
        if (r2 >= 0.5)
        {
            myProxyOrog->setInversionIsSignificative(false);
            myProxyOrog->setLapseRateH1(NODATA);
            myProxyOrog->setInversionLapseRate(NODATA);
            myProxyOrog->setRegressionSlope(std::min(m, float(0.0)));
            myProxyOrog->setRegressionR2(r2);
            myProxyOrog->setLapseRateT0(q);
            myProxyOrog->setLapseRateT1(NODATA);
            return true;
        }

        /*! case 1: analysis only above inversion, flat lapse rate below */
        myProxyOrog->setInversionLapseRate(0.);
        if (myData2.size() >= MIN_REGRESSION_POINTS)  
        {
            safeLinearRegression(myHeights2, myData2, &q2, &m2, &r22);

            if (r22 >= mySignificativeR2)
            {
                myProxyOrog->setRegressionSlope(std::min(m2, float(0.0)));
                myProxyOrog->setLapseRateT0(q2 + m2 * myProxyOrog->getLapseRateH1());
                myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT0());
                myProxyOrog->setRegressionR2(r22);
                return true;
            }
            else
            {
                safeLinearRegression(myIntervalsHeight2, myIntervalsValues2, &q2, &m2, &r22);
                if (r22 >= mySignificativeR2)
                {
                    myProxyOrog->setRegressionSlope(std::min(m2, float(0.0)));
                    myProxyOrog->setLapseRateT0(q2 + m2 * myProxyOrog->getLapseRateH1());
                    myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT0());
                    myProxyOrog->setRegressionR2(r22);
                    return true;
                }
            }
        }

        myProxyOrog->setInversionIsSignificative(false);
        myProxyOrog->setLapseRateH1(NODATA);
        myProxyOrog->setInversionLapseRate(NODATA);
        myProxyOrog->setLapseRateT1(NODATA);

        /*! case 2: regression with data */
        if (r2 >= mySignificativeR2)
        {
            myProxyOrog->setRegressionSlope(std::min(m, 0.f));
            myProxyOrog->setLapseRateT0(q);
            myProxyOrog->setRegressionR2(r2);
            return true;
        }
        else
        {
            myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
            if (m > 0.)
                myProxyOrog->setRegressionSlope(0.);
            else
                myProxyOrog->setRegressionSlope(climateLapseRate);

            return true;
        }
    }

    /*! significance analysis */
    safeLinearRegression(myHeights2, myData2, &q2, &m2, &r22);

    myProxyOrog->setRegressionR2(r22);

    if (r2_values >= mySignificativeR2Inv && r22 >= mySignificativeR2)
    {
        if (m2 > 0.)        // lapserate above inversion can't be positive
        {
            m2 = 0.;
            q2 = myProxyOrog->getLapseRateT1();
        }

        findLinesIntersection(q1, m1, q2, m2, &x, &y);
        myProxyOrog->setLapseRateT0(q1);
        myProxyOrog->setLapseRateT1(y);
        myProxyOrog->setInversionLapseRate(m1);
        myProxyOrog->setRegressionSlope(m2);
        myProxyOrog->setLapseRateH1(x);
        if (myProxyOrog->getLapseRateH1() > maxHeightInv)
        {
            myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT1() - (myProxyOrog->getLapseRateH1() - maxHeightInv) * myProxyOrog->getRegressionSlope());
            myProxyOrog->setLapseRateH1(maxHeightInv);
            if (myProxyOrog->getLapseRateH1() > myProxyOrog->getLapseRateH0())
            {
                myProxyOrog->setInversionLapseRate((myProxyOrog->getLapseRateT1() - myProxyOrog->getLapseRateT0())
                                                   / (myProxyOrog->getLapseRateH1() - myProxyOrog->getLapseRateH0()));
            }
        }
        return true;
    }
    else if (r2_values < mySignificativeR2Inv && r22 >= mySignificativeR2)
    {
        if (m2 > 0.)        // lapserate above inversion can't be positive
        {
            m2 = 0.;
            q2 = myProxyOrog->getLapseRateT1();
        }

        safeLinearRegression(myIntervalsHeight1, myIntervalsValues1, &q, &m, &r2);

        myProxyOrog->setRegressionSlope(m2);
        if (r2 >= mySignificativeR2Inv && m > 0.f)
        {
            if (findLinesIntersectionAboveThreshold(q, m, q2, m2, minInversionAltitude, &x, &y))
            {
                myProxyOrog->setLapseRateH1(x);
                myProxyOrog->setLapseRateT0(q);
                myProxyOrog->setLapseRateT1(y);
                myProxyOrog->setInversionLapseRate(m);
                if (myProxyOrog->getLapseRateH1() > maxHeightInv)
                {
                    myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT1() - (myProxyOrog->getLapseRateH1() - maxHeightInv) * myProxyOrog->getRegressionSlope());
                    myProxyOrog->setLapseRateH1(maxHeightInv);
                    if (myProxyOrog->getLapseRateH1() > myProxyOrog->getLapseRateH0())
                    {
                        myProxyOrog->setInversionLapseRate((myProxyOrog->getLapseRateT1() - myProxyOrog->getLapseRateT0())
                                                           / (myProxyOrog->getLapseRateH1() - myProxyOrog->getLapseRateH0()));
                    }
                }
                return true;
            }
        }
        else
        {
            myProxyOrog->setInversionLapseRate(0.);
            myProxyOrog->setLapseRateT1(q2 + m2 * myProxyOrog->getLapseRateH1());
            myProxyOrog->setLapseRateT0(myProxyOrog->getLapseRateT1());
            return true;
        }
    }
    else if (r2_values >= mySignificativeR2Inv && r22 < mySignificativeR2)
    {
        myProxyOrog->setLapseRateT0(q1);
        myProxyOrog->setInversionLapseRate(m1);

        safeLinearRegression(myIntervalsHeight2, myIntervalsValues2, &q, &m, &r2);
        if (r2 >= mySignificativeR2)
        {
            if (m > 0.)     //  lapserate above inversion can't be positive
            {
                m = 0.;
                q = myIntervalsValues2[0];      // avg temperature of first interval after inversion
            }
            myProxyOrog->setRegressionSlope(m);
            findLinesIntersection(myProxyOrog->getLapseRateT0(), myProxyOrog->getInversionLapseRate(), q, myProxyOrog->getRegressionSlope(), &x, &y);
            myProxyOrog->setLapseRateH1(x);
            myProxyOrog->setLapseRateT1(y);
        }
        else
        {
            myProxyOrog->setRegressionSlope(climateLapseRate);
            findLinesIntersection(myProxyOrog->getLapseRateT0(), myProxyOrog->getInversionLapseRate(), myProxyOrog->getLapseRateT1() - myProxyOrog->getRegressionSlope()* myProxyOrog->getLapseRateH1(), myProxyOrog->getRegressionSlope(), &x, &y);
            myProxyOrog->setLapseRateH1(x);
            myProxyOrog->setLapseRateT1(y);
        }
        return true;
    }
    else if (r2_values < mySignificativeR2Inv && r22 < mySignificativeR2)
    {
        safeLinearRegression(myIntervalsHeight1, myIntervalsValues1, &q, &m, &r2);

        if (r2 >= mySignificativeR2Inv && m > 0.f)
        {
            myProxyOrog->setLapseRateT0(q);
            myProxyOrog->setInversionLapseRate(m);
            myProxyOrog->setLapseRateT1(q + m * myProxyOrog->getLapseRateH1());
        }
        else
        {
            myProxyOrog->setInversionLapseRate(0.);
            myProxyOrog->setLapseRateT0(myIntervalsValues[0]);
            myProxyOrog->setLapseRateT1(myProxyOrog->getLapseRateT0());
        }

        safeLinearRegression(myIntervalsHeight2, myIntervalsValues2, &q, &m, &r2);

        if (r2 >= mySignificativeR2)
        {
            // check lapserate (no positive values)
            if (m > 0.)
            {
                m = 0.;
                q = myIntervalsValues2[0];      // avg temperature of first interval after inversion
            }
            myProxyOrog->setRegressionSlope(m);
            if (findLinesIntersectionAboveThreshold(myProxyOrog->getLapseRateT0(), myProxyOrog->getInversionLapseRate(),
                                                    q, myProxyOrog->getRegressionSlope(), minInversionAltitude, &x, &y))
            {
                myProxyOrog->setLapseRateH1(x);
                myProxyOrog->setLapseRateT1(y);
                return true;
            }
        }
        else
        {
            myProxyOrog->setRegressionSlope(climateLapseRate);
            return true;
        }
    }

    myProxyOrog->initializeOrography();
    return (regressionGeneric(myPoints, interpolationSettings, orogProxyPos, false));
}


static float computeShepardInitialRadius(float area, unsigned int allPointsNr, unsigned int minPointsNr)
{
    return float(sqrt((minPointsNr * area) / (float(PI) * allPointsNr)));
}


/*!
 * \brief index-based neighbour search for Shepard: no copies of the data points.
 * \param distances     distances of all input points (0 = excluded point)
 * \param boundingArea  area of the points bounding box (for the initial radius)
 * \param neighbourIdx  [out] indices of the selected points
 * \return search radius, NODATA if no valid point
 */
static float shepardSearchNeighbourIndex(const std::vector<float> &distances, float boundingArea,
                                         std::vector<int> &neighbourIdx)
{
    const int nrPoints = int(distances.size());
    const float shepardInitialRadius = computeShepardInitialRadius(boundingArea, unsigned(nrPoints), SHEPARD_AVG_NRPOINTS);

    auto byDistance = [&distances](int i1, int i2) { return distances[i1] < distances[i2]; };

    // define a first neighborhood inside initial radius
    neighbourIdx.clear();
    for (int i = 0; i < nrPoints; i++)
    {
        if (distances[i] <= shepardInitialRadius && distances[i] > 0)
            neighbourIdx.push_back(i);
    }

    if (neighbourIdx.size() < SHEPARD_MIN_NRPOINTS)
    {
        // nearest valid points (same selection as sortPointsByDistance)
        neighbourIdx.clear();
        for (int i = 0; i < nrPoints; i++)
        {
            if (! isEqual(distances[i], 0) && ! isEqual(distances[i], NODATA))
                neighbourIdx.push_back(i);
        }

        if (neighbourIdx.empty())
            return NODATA;

        std::sort(neighbourIdx.begin(), neighbourIdx.end(), byDistance);
        if (neighbourIdx.size() > SHEPARD_MIN_NRPOINTS)
            neighbourIdx.resize(SHEPARD_MIN_NRPOINTS);

        return distances[neighbourIdx.back()] + float(EPSILON);
    }

    if (neighbourIdx.size() > SHEPARD_MAX_NRPOINTS)
    {
        std::sort(neighbourIdx.begin(), neighbourIdx.end(), byDistance);
        neighbourIdx.resize(SHEPARD_MAX_NRPOINTS);

        return distances[neighbourIdx.back()] + float(EPSILON);
    }

    return shepardInitialRadius;
}


float shepardSearchNeighbour(const std::vector<Crit3DInterpolationDataPoint> &inputPoints,
                             const std::vector<float> &inputDistances,
                             Crit3DInterpolationSettings &interpolationSettings,
                             std::vector<Crit3DInterpolationDataPoint> &outputPoints,
                             std::vector<float> &outputDistances)
{
    std::vector<int> neighbourIdx;
    const float radius = shepardSearchNeighbourIndex(inputDistances, interpolationSettings.getPointsBoundingBoxArea(), neighbourIdx);

    outputPoints.clear();
    outputDistances.clear();
    outputPoints.reserve(neighbourIdx.size());
    outputDistances.reserve(neighbourIdx.size());
    for (int i : neighbourIdx)
    {
        outputPoints.push_back(inputPoints[i]);
        outputDistances.push_back(inputDistances[i]);
    }

    return radius;
}


float shepardIdw(const std::vector <Crit3DInterpolationDataPoint>& myPoints, std::vector <float> &distances,
                 Crit3DInterpolationSettings &interpolationSettings, float x, float y)
{
    // per-thread buffers: no allocation for every cell
    thread_local std::vector<int> idx;
    thread_local std::vector<double> weight, t, S;

    const float radius = shepardSearchNeighbourIndex(distances, interpolationSettings.getPointsBoundingBoxArea(), idx);

    const unsigned nrValid = unsigned(idx.size());
    if (nrValid == 0)
        return NODATA;

    weight.assign(nrValid, 0.);
    t.assign(nrValid, 0.);
    S.assign(nrValid, 0.);

    double weightSum = 0;
    const double radius_3 = radius / 3.;
    const double radius_27_4 = 6.75 / radius;

    for (unsigned i=0; i < nrValid; i++)
    {
        const float dist = distances[idx[i]];
        if (dist > EPSILON)
        {
            if (dist <= radius_3)
            {
                S[i] = 1 / dist;
            }
            else if (dist <= radius)
            {
                const double tmp = (dist / radius) - 1;
                S[i] = radius_27_4 * tmp * tmp;
            }
            else
                S[i] = 0;

            weightSum += S[i];
        }
    }

    if (weightSum == 0)
        return NODATA;

    // including direction
    for (unsigned i=0; i < nrValid; i++)
    {
        const Crit3DInterpolationDataPoint &pi = myPoints[idx[i]];
        const float di = distances[idx[i]];

        for (unsigned j=0; j < nrValid; j++)
        {
            if (i != j)
            {
                const Crit3DInterpolationDataPoint &pj = myPoints[idx[j]];
                const double cosine = ( (x - pi.point->utm.x) * (x - pj.point->utm.x)
                                       + (y - pi.point->utm.y) * (y - pj.point->utm.y))
                                      / (di * distances[idx[j]]);
                t[i] += S[j] * (1 - cosine);
            }
        }

        t[i] /= weightSum;
    }

    // weights
    weightSum = 0;
    for (unsigned i=0; i < nrValid; i++)
    {
        weight[i] = S[i] * S[i] * (1 + t[i]);
        weightSum += weight[i];
    }
    for (unsigned i=0; i < nrValid; i++)
        weight[i] /= weightSum;

    double result = 0;
    for (unsigned i=0; i < nrValid; i++)
        result += weight[i] * myPoints[idx[i]].value;

    return float(result);
}


float modifiedShepardIdw(const std::vector <Crit3DInterpolationDataPoint> &myPoints, std::vector <float> &myDistances,
                         Crit3DInterpolationSettings &interpolationSettings, float radius, float x, float y)
{
    // per-thread buffers: no allocation for every cell
    thread_local std::vector<int> idx;
    thread_local std::vector<double> weight, t, s;

    if (isEqual(radius, NODATA))
    {
        radius = shepardSearchNeighbourIndex(myDistances, interpolationSettings.getPointsBoundingBoxArea(), idx);
    }
    else
    {
        // all points (local detrending: the radius is the local selection radius)
        idx.resize(myPoints.size());
        for (std::size_t i = 0; i < myPoints.size(); ++i)
            idx[i] = int(i);
    }

    const std::size_t nrPoints = idx.size();
    if (nrPoints == 0)
        return NODATA;

    weight.assign(nrPoints, 0.);
    t.assign(nrPoints, 0.);
    s.assign(nrPoints, 0.);

    double weightSum = 0.0;
    for (std::size_t i=0; i < nrPoints; ++i)
    {
        const float dist = myDistances[idx[i]];
        if (dist > EPSILON && dist <= radius)
        {
            s[i] = (radius - dist) / (radius * dist);
            weightSum += s[i];
        }
    }

    if (weightSum == 0.0)
        return NODATA;

    // direction
    const double invWeightSum = 1.0 / weightSum;
    for (std::size_t i=0; i < nrPoints; ++i)
    {
        const float di = myDistances[idx[i]];
        if (s[i] == 0.0 || di <= 0.0)
            continue;

        const double xi = myPoints[idx[i]].point->utm.x;
        const double yi = myPoints[idx[i]].point->utm.y;

        for (std::size_t j=0; j < nrPoints; ++j)
        {
            const float dj = myDistances[idx[j]];
            if (i==j || s[j]==0.0 || dj <= 0.0)
                continue;

            const double xj = myPoints[idx[j]].point->utm.x;
            const double yj = myPoints[idx[j]].point->utm.y;
            const double cosine = ((x - xi)*(x - xj) + (y - yi)*(y - yj)) / (di * dj);

            t[i] += s[j] * (1.0 - cosine);
        }
        t[i] *= invWeightSum;
    }

    // weights
    weightSum = 0.0;
    for (std::size_t i=0; i < nrPoints; ++i)
    {
        weight[i] = s[i] * s[i] * (1.0 + t[i]);
        weightSum += weight[i];
    }

    const double invWeightSumFinal = 1.0 / weightSum;
    for (std::size_t i=0; i < nrPoints; ++i)
        weight[i] *= invWeightSumFinal;

    double result = 0.0;
    for (std::size_t i=0; i < nrPoints; ++i)
        result += weight[i] * myPoints[idx[i]].value;

    return float(result);
}


float inverseDistanceWeighted(const std::vector<Crit3DInterpolationDataPoint> &pointList, const std::vector<float>& distances)
{
    double sum = 0;
    double sumWeights = 0;
    const std::size_t nrPoints = pointList.size();

    for (std::size_t i = 0; i < nrPoints; ++i)
    {
        if (distances[i] > EPSILON)
        {
            // weight inversely proportional to the cube of the distance
            double dist_km = static_cast<double>(distances[i]) / 10000.;
            double weight = 1.0 / (dist_km * dist_km * dist_km);

            sumWeights += weight;
            sum += static_cast<double>(pointList[i].value) * weight;
        }
    }

    return (sumWeights > 0.0) ? static_cast<float>(sum / sumWeights) : NODATA;
}


bool localSelection(const std::vector <Crit3DInterpolationDataPoint> &inputPoints,
                    std::vector <Crit3DInterpolationDataPoint> &selectedPoints,
                    float x, float y, Crit3DInterpolationSettings& interpolationSettings, bool excludeSupplemental)
{
    // search more stations to assure min points with all valid proxies
    float ratioMinPoints = 1.2f;
    unsigned minPoints = unsigned(interpolationSettings.getMinPointsLocalDetrending() * ratioMinPoints);

    if (inputPoints.size() <= minPoints)
    {
        selectedPoints = inputPoints;
        interpolationSettings.setLocalRadius(computeShepardInitialRadius(interpolationSettings.getPointsBoundingBoxArea(),
                                                              unsigned(inputPoints.size()), minPoints));
        return true;
    }

    std::vector<float> distances(inputPoints.size());
    for (std::size_t i = 0; i < inputPoints.size() ; ++i)
    {
        distances[i] = gis::computeDistance(x, y, float((inputPoints[i]).point->utm.x), float((inputPoints[i]).point->utm.y));
    }

    unsigned int nrValid = 0;
    unsigned int nrPrimaries = 0;
    float maxDistance = 0;              // [m]
    float stepRadius = 7500;            // [m]
    float r0 = 0;                       // [m]
    float r1 = stepRadius;              // [m]
    bool beyondLastPoint = false;

    std::vector<float> selectedDistances;
    selectedPoints.clear();

    while (((! interpolationSettings.getUseLapseRateCode() && nrValid < minPoints)
            || (interpolationSettings.getUseLapseRateCode() && nrPrimaries < minPoints)) && !beyondLastPoint)
    {
        beyondLastPoint = true;
        for (unsigned int i=0; i < inputPoints.size(); i++)
        {
            if ((! isEqual(distances[i], NODATA) && distances[i] > r0 && distances[i] <= r1)
                && ! (interpolationSettings.getUseLapseRateCode() && excludeSupplemental && inputPoints[i].lapseRateCode == supplemental))
            {
                selectedPoints.push_back(inputPoints[i]);
                selectedDistances.push_back(distances[i]);
                nrValid++;

                if (distances[i] > maxDistance)
                {
                    maxDistance = distances[i];
                }

                if (checkLapseRateCode(inputPoints[i].lapseRateCode, interpolationSettings.getUseLapseRateCode(), true))
                {
                    nrPrimaries++;
                }
            }

             //check if there are still stations beyond current r1 value
            if ( beyondLastPoint && distances[i] > r1 && !(interpolationSettings.getUseLapseRateCode()
                 && excludeSupplemental && inputPoints[i].lapseRateCode == supplemental) )
                beyondLastPoint = false;
        }

        if (nrValid > unsigned(minPoints * 0.8)) stepRadius = 1000;

        r0 = r1;
        r1 += stepRadius;
    }

    if (! isEqual(maxDistance, 0))
    {
        for (std::size_t i=0; i < selectedPoints.size(); i++)
        {
            selectedPoints[i].regressionWeight = std::max(1.f - selectedDistances[i] / maxDistance, float(EPSILON));

            //selectedPoints[i].regressionWeight = std::max(std::exp(-selectedPoints[i].distance*selectedPoints[i].distance/((0.5*maxDistance)*(0.5*maxDistance))),EPSILON);
            //selectedPoints[i].regressionWeight = float(std::max((-(1/std::pow(maxDistance,4)*(std::pow(selectedPoints[i].distance,4)))+1),EPSILON));
            //selectedPoints[i].regressionWeight = 1;
        }
    }
    interpolationSettings.setLocalRadius(maxDistance);

    return (! selectedPoints.empty());
}


bool checkPrecipitationZero(const std::vector<Crit3DInterpolationDataPoint> &myPoints, float precThreshold, int &nrValidData)
{
    nrValidData = 0;

    for (unsigned int i = 0; i < myPoints.size(); i++)
    {
        if (myPoints[i].isActive)
            if (! isEqual(myPoints[i].value, NODATA))
                if (myPoints[i].value >= precThreshold)
                    nrValidData++;
    }

    return (nrValidData == 0);
}


// predisposta per eventuale aggiunta wind al detrend
bool isThermal(meteoVariable myVar)
{
    if ( myVar == airTemperature ||
        myVar == airDewTemperature ||
        myVar == dailyAirTemperatureAvg ||
        myVar == dailyAirTemperatureMax ||
        myVar == dailyAirTemperatureMin ||
        myVar == dailyReferenceEvapotranspirationHS ||
        myVar == elaborationVar )
        return true;
    else
        return false;
}


bool getUseDetrendingVar(meteoVariable myVar)
{
    if ( myVar == airTemperature ||
        myVar == airDewTemperature ||
        myVar == dailyAirTemperatureAvg ||
        myVar == dailyAirTemperatureMax ||
        myVar == dailyAirTemperatureMin ||
        myVar == dailyReferenceEvapotranspirationHS ||
        myVar == atmPressure ||
        myVar == elaborationVar )
        return true;
    else
        return false;
}

bool getUseTdVar(meteoVariable myVar)
{
    //exclude large scale variables
    if (myVar == precipitation ||
        myVar == dailyPrecipitation ||
        myVar == globalIrradiance ||
        myVar == atmTransmissivity ||
        myVar == dailyGlobalRadiation ||
        myVar == atmPressure ||
        myVar == dailyWaterTableDepth)

        return false;
    else
        return true;
}

void detrendPoints(std::vector <Crit3DInterpolationDataPoint> &myPoints, Crit3DInterpolationSettings &interpolationSettings,
                   meteoVariable myVar, unsigned pos)
{
    float detrendValue, proxyValue;
    unsigned myIndex;
    Crit3DInterpolationDataPoint* myPoint;
    Crit3DProxy* myProxy;

    if (! getUseDetrendingVar(myVar)) return;

    myProxy = interpolationSettings.getProxy(pos);

    for (myIndex = 0; myIndex < myPoints.size(); myIndex++)
    {
        detrendValue = 0;
        myPoint = &(myPoints[myIndex]);

        proxyValue = myPoint->getProxyValue(pos);

        if (getProxyPragaName(myProxy->getName()) == proxyHeight)
        {
            if (proxyValue != NODATA)
            {
                float LR_above = myProxy->getRegressionSlope();
                if (myProxy->getInversionIsSignificative())
                {
                    float LR_H1 = myProxy->getLapseRateH1();
                    float LR_H0 = myProxy->getLapseRateH0();
                    float LR_below = myProxy->getInversionLapseRate();

                    if (proxyValue <= LR_H1)
                        detrendValue = std::max(proxyValue - LR_H0, 0.f) * LR_below;
                    else
                        detrendValue = ((LR_H1 - LR_H0) * LR_below) + (proxyValue - LR_H1) * LR_above;
                }
                else
                    detrendValue = std::max(proxyValue, 0.f) * LR_above;
            }
        }

        else
        {
            if (proxyValue != NODATA)
                if (myProxy->getRegressionR2() >= interpolationSettings.getMinRegressionR2())
                    detrendValue = proxyValue * myProxy->getRegressionSlope();
        }

        myPoint->value -= detrendValue;
    }
}


float retrend(meteoVariable myVar, const std::vector<double>& proxyValues, Crit3DInterpolationSettings &interpolationSettings)
{
    if (! getUseDetrendingVar(myVar))
        return 0.;

    double retrendValue = 0.;
    double myProxyValue;
    float proxySlope;
    const Crit3DProxyCombination &myCombination = interpolationSettings.getCurrentCombination();
    const unsigned heightPos = interpolationSettings.getIndexHeight();     // unsigned(NODATA) if missing

    if (interpolationSettings.getUseMultipleDetrending())
    {
        thread_local std::vector <double> activeProxyValues;

        // functions have been set in setFittingParameters_elevation and _otherProxies (height proxy first)
        const auto &myFunc = interpolationSettings.getFittingFunction();
        // parameters have been set after bestFitting function in multipleDetrendingElevation
        // and multipleDetrending (height proxy first)
        auto &fittingParameters = interpolationSettings.getFittingParameters();

        if (getMultipleDetrendingValues(interpolationSettings, proxyValues, activeProxyValues, myFunc, fittingParameters))
        {
            if (! myFunc.empty() && ! fittingParameters.empty())
            {
                retrendValue = float(functionSum(myFunc, activeProxyValues, fittingParameters));
            }
        }
    }
    else
    {
        for (int pos=0; pos < int(interpolationSettings.getProxyNr()); pos++)
        {
            auto myProxy = interpolationSettings.getProxy(pos);

            if (myCombination.isProxyActive(pos) && myCombination.isProxySignificant(pos))
            {
                myProxyValue = interpolationSettings.getProxyValue(pos, proxyValues);

                if (myProxyValue != NODATA)
                {
                    proxySlope = myProxy->getRegressionSlope();

                    if (unsigned(pos) == heightPos)
                    {
                        if (interpolationSettings.getUseThermalInversion() && myProxy->getInversionIsSignificative())
                        {
                            float LR_H0 = myProxy->getLapseRateH0();
                            float LR_H1 = myProxy->getLapseRateH1();
                            float LR_Below = myProxy->getInversionLapseRate();
                            if (myProxyValue <= LR_H1)
                                retrendValue += (std::max(myProxyValue - LR_H0, 0.) * LR_Below);
                            else
                                retrendValue += ((LR_H1 - LR_H0) * LR_Below) + (myProxyValue - LR_H1) * proxySlope;
                        }
                        else
                            retrendValue += std::max(myProxyValue, 0.) * proxySlope;
                    }
                    else
                        retrendValue += myProxyValue * proxySlope;
                }
            }
        }
    }

    return float(retrendValue);
}


bool regressionOrography(std::vector <Crit3DInterpolationDataPoint> &myPoints,
                         Crit3DProxyCombination myCombination, Crit3DInterpolationSettings &interpolationSettings,
                         Crit3DClimateParameters* climateParameters,
                         Crit3DTime myTime, meteoVariable myVar, int orogProxyPos)
{
    if (getUseDetrendingVar(myVar))
    {
        if (isThermal(myVar))
        {
            if (myCombination.getUseThermalInversion())
                return regressionOrographyT(myPoints, interpolationSettings, climateParameters, myTime, myVar, orogProxyPos, true);
            else
                return regressionSimpleT(myPoints, interpolationSettings, climateParameters, myTime, myVar, orogProxyPos);
        }
        else
        {
            return regressionGeneric(myPoints, interpolationSettings, orogProxyPos, false);
        }
    }
    else
    {
        return false;
    }
}


void detrending(std::vector <Crit3DInterpolationDataPoint> &myPoints, Crit3DProxyCombination inCombination,
                Crit3DInterpolationSettings &interpolationSettings, Crit3DClimateParameters* climateParameters,
                meteoVariable myVar, Crit3DTime myTime)
{
    if (! getUseDetrendingVar(myVar))
        return;

    interpolationSettings.setCurrentCombination(inCombination);
    const int numberOfproxy = (int)interpolationSettings.getProxyNr();

    for (int pos=0; pos < numberOfproxy; pos++)
    {
        if (inCombination.isProxyActive(pos))
        {
            Crit3DProxy* myProxy = interpolationSettings.getProxy(pos);
            interpolationSettings.setSignificantCurrentCombination(pos, false);

            if (getProxyPragaName(myProxy->getName()) == proxyHeight)
            {
                if (regressionOrography(myPoints, inCombination, interpolationSettings, climateParameters, myTime, myVar, pos))
                {
                    if (isThermal(myVar))
                    {
                        /*! check max lapse rate: 20 C / 1000 m */
                        const float maxLapseRate = -0.02f;
                        const float slope = myProxy->getRegressionSlope();
                        if (!isEqual(slope, NODATA) && slope < maxLapseRate)
                            myProxy->setRegressionSlope(maxLapseRate);
                    }

                    interpolationSettings.setSignificantCurrentCombination(pos, true);
                    detrendPoints(myPoints, interpolationSettings, myVar, pos);
                }
            }
            else
            {
                if (regressionGeneric(myPoints, interpolationSettings, pos, false))
                {
                    interpolationSettings.setSignificantCurrentCombination(pos, true);
                    detrendPoints(myPoints, interpolationSettings, myVar, pos);
                }
            }
        }
    }
}


bool proxyValidity(const std::vector <Crit3DInterpolationDataPoint> &myPoints, int proxyPos,
                   float stdDevThreshold, double &avg, double &stdDev)
{
    std::vector<float> proxyValues;
    //const int MIN_NR = 10;
    const int MIN_NR = 5;

    avg = NODATA;
    stdDev = NODATA;

    double sum = 0;
    for (unsigned i = 0; i < myPoints.size(); i++)
    {
        if (myPoints[i].isActive)
        {
            float myValue = myPoints[i].getProxyValue(proxyPos);
            if (myValue != NODATA)
            {
                proxyValues.push_back(myValue);
                sum += myValue;
            }
        }
    }

    if (proxyValues.size() < MIN_NR) return false;

    avg = sum / proxyValues.size();

    sum = 0;
    for (unsigned i = 0; i < proxyValues.size(); i++)
    {
        sum += (proxyValues[i] - avg) * (proxyValues[i] - avg);
    }

    stdDev = sqrt(sum / (proxyValues.size() - 1));

    if (stdDevThreshold != NODATA)
        return (stdDev > stdDevThreshold);
    else
        return true;
}


bool proxyValidityWeighted(const std::vector <Crit3DInterpolationDataPoint> &myPoints, int proxyPos, float stdDevThreshold)
{
    if (isEqual(stdDevThreshold, NODATA))
        return true;

    std::vector<double> data, weights;

    for (size_t i = 0; i < myPoints.size(); i++)
    {
        if (! isEqual(myPoints[i].getProxyValue(proxyPos), NODATA))
        {
            data.push_back(myPoints[i].getProxyValue(proxyPos));
            weights.push_back(myPoints[i].regressionWeight);
        }
    }

    if ( data.empty() ) {
        // Handle the case when there is no data or weights
        return false;
    }

    double sum_weights = 0.0;
    double sum_weighted_data = 0.0;
    double sum_squared_weighted_data = 0.0;

    // Calculate the necessary sums for weighted variance calculation
    for (size_t i = 0; i < data.size(); i++)
    {
        sum_weights += weights[i];
        sum_weighted_data += data[i] * weights[i];
        sum_squared_weighted_data += data[i] * data[i] * weights[i];
    }

    if (sum_weights <= EPSILON)
        return false;

    // Calculate the weighted variance
    const double weighted_mean = sum_weighted_data / sum_weights;
    double variance = (sum_squared_weighted_data / sum_weights) - (weighted_mean * weighted_mean);

    variance = std::max(0.0, variance);
    const double stdDev = std::sqrt(variance);

    return (stdDev > stdDevThreshold);
}


bool setMultipleDetrendingHeightTemperatureRange(Crit3DInterpolationSettings &interpolationSettings)
{
    if (interpolationSettings.getPointsRange().empty() || !interpolationSettings.getUseMultipleDetrending())
        return false;

    Crit3DProxyCombination myCombination = interpolationSettings.getSelectedCombination();

    for (unsigned i=0; i < myCombination.getProxySize(); i++)
    {
        if (myCombination.isProxyActive(i) == true)
        {
            if (getProxyPragaName(interpolationSettings.getProxy(i)->getName()) == proxyHeight)
            {
                const double MIN_T = interpolationSettings.getPointsRange()[0];
                const double MAX_T = interpolationSettings.getPointsRange()[1];

                std::vector<double> tempParam;
                tempParam = interpolationSettings.getProxy(i)->getFittingParametersRange();
                if (!tempParam.empty())
                {
                    if (interpolationSettings.getChosenElevationFunction() == piecewiseTwo)
                    {
                        tempParam[1] = MIN_T-2;
                        tempParam[5] = MAX_T+6;
                        interpolationSettings.addFittingFunction(lapseRatePiecewise_two);
                    }
                    else if (interpolationSettings.getChosenElevationFunction() == piecewiseThreeFree)
                    {
                        tempParam[1] = MIN_T-2;
                        tempParam[7] = MAX_T+6;
                        interpolationSettings.addFittingFunction(lapseRatePiecewise_three_free);
                    }
                    else if (interpolationSettings.getChosenElevationFunction() == piecewiseThree)
                    {
                        tempParam[1] = MIN_T-2;
                        tempParam[6] = MAX_T+6;
                        interpolationSettings.addFittingFunction(lapseRatePiecewise_three);
                    }
                    interpolationSettings.getProxy(i)->setFittingParametersRange(tempParam);
                }

                calculateFirstGuessCombinations(interpolationSettings.getProxy(i));
            }
        }
    }

    return true;
}


void calculateFirstGuessCombinations(Crit3DProxy* myProxy)
{
    std::vector<double> tempParam = myProxy->getFittingParametersRange();
    std::vector <int> firstGuessPosition = myProxy->getFittingFirstGuess();
    std::vector <double> tempFirstGuess;
    int numSteps = 15;
    std::vector <double> stepSize;

    unsigned nrParam = unsigned(tempParam.size()/2);

    // the first-guess scan needs parameters 0 and 2 (piecewiseTwo: only 0)
    const unsigned minNrParam = (myProxy->getFittingFunctionName() == piecewiseTwo) ? 1 : 3;
    if (nrParam < minNrParam || firstGuessPosition.size() < nrParam)
    {
        myProxy->setFirstGuessCombinations(std::vector<std::vector<double>>());
        return;
    }

    for (unsigned j=0; j < nrParam; j++)
    {
        const double min_ = tempParam[j];
        const double max_ = tempParam[nrParam+j];
        stepSize.push_back((max_ - min_)/numSteps);
        if (firstGuessPosition[j] == 0)
            tempFirstGuess.push_back(min_);
        else if (firstGuessPosition[j] == 1)
            tempFirstGuess.push_back((min_ + max_) / 2);
        else
            tempFirstGuess.push_back(max_);
    }

    std::vector <std::vector<double>> firstGuessCombinations;
    std::vector <double> firstGuessParam = tempFirstGuess;
    firstGuessCombinations.push_back(tempFirstGuess);
    std::vector<int> paramIndex;

    if (myProxy->getFittingFunctionName() == piecewiseTwo)
        paramIndex = {0};
    else
        paramIndex = {0,2};

    for (int k = 0; k < int(paramIndex.size()); k++)
    {
        const int guessPos = firstGuessPosition[paramIndex[k]];   // position is indexed by parameter

        for (int m = 1; m < numSteps+1; m++)
        {
            if (guessPos == 0)
            {
                tempFirstGuess[paramIndex[k]] = firstGuessParam[paramIndex[k]] + m * stepSize[paramIndex[k]];
                firstGuessCombinations.push_back(tempFirstGuess);
                tempFirstGuess = firstGuessParam;
            }
            else if (guessPos == 2)
            {
                tempFirstGuess[paramIndex[k]] = firstGuessParam[paramIndex[k]] - m * stepSize[paramIndex[k]];
                firstGuessCombinations.push_back(tempFirstGuess);
                tempFirstGuess = firstGuessParam;
            }
            else
            {
                if (m < int((numSteps)/2)+1)
                {
                    tempFirstGuess[paramIndex[k]] = std::min(firstGuessParam[paramIndex[k]] + m * stepSize[paramIndex[k]], tempParam[nrParam+paramIndex[k]]);
                    firstGuessCombinations.push_back(tempFirstGuess);
                    tempFirstGuess = firstGuessParam;

                    tempFirstGuess[paramIndex[k]] = std::max(firstGuessParam[paramIndex[k]] - m * stepSize[paramIndex[k]], tempParam[paramIndex[k]]);
                    firstGuessCombinations.push_back(tempFirstGuess);
                    tempFirstGuess = firstGuessParam;
                }
            }
        }
    }

    myProxy->setFirstGuessCombinations(firstGuessCombinations);
}


bool setFittingParameters_elevation(int elevationPos, Crit3DInterpolationSettings &interpolationSettings,
                             std::function<double(double, std::vector<double>&)>& myFunc,
                             std::vector<double> &paramMin, std::vector<double> &paramMax,
                             std::vector<double> &paramDelta, std::vector<double> &paramFirstGuess,
                             std::vector<double> &stepSize, int numSteps,
                             std::string &errorStr)
{
    const double RATIO_DELTA = 800;

    if (interpolationSettings.getChosenElevationFunction() == piecewiseTwo)
    {
        myFunc = lapseRatePiecewise_two;
    }
    else if (interpolationSettings.getChosenElevationFunction() == piecewiseThreeFree)
    {
        myFunc = lapseRatePiecewise_three_free;
    }
    else if (interpolationSettings.getChosenElevationFunction() == piecewiseThree)
    {
        myFunc = lapseRatePiecewise_three;
    }
    else
    {
        errorStr = "Missing or wrong fitting function for proxy: height";
        return false;
    }

    std::vector <double> myParam = interpolationSettings.getProxy(elevationPos)->getFittingParametersRange();
    unsigned int nrParam = unsigned(myParam.size() / 2);

    if (nrParam == 0)
    {
        errorStr = "Missing fitting parameters for proxy: height";
        return false;
    }

    double min_,max_;
    for (unsigned j=0; j < nrParam; j++)
    {
        min_ = myParam[j];
        max_ = myParam[nrParam+j];
        paramMin.push_back(min_);
        paramMax.push_back(max_);
        paramDelta.push_back((max_ - min_) / RATIO_DELTA);
        paramFirstGuess.push_back((max_ + min_) / 2);
        stepSize.push_back((max_ - min_)/numSteps);
    }

    return true;
}


bool setFittingParameters_otherProxies(int elevationPos, Crit3DInterpolationSettings &interpolationSettings,
                                     std::vector<std::function<double(double, std::vector<double>&)>>& myFunc,
                                     std::vector <std::vector<double>> &paramMin, std::vector <std::vector<double>> &paramMax,
                                     std::vector <std::vector<double>> &paramDelta, std::vector <std::vector<double>> &paramFirstGuess,
                                     std::string &errorStr)
{
    const double RATIO_DELTA = 1000;

    Crit3DProxyCombination myCombination = interpolationSettings.getCurrentCombination();

    for (unsigned i=0; i < myCombination.getProxySize(); i++)
    {
        if (i != unsigned(elevationPos) && myCombination.isProxyActive(i) && myCombination.isProxySignificant(i))
        {
            interpolationSettings.addFittingFunction(functionLinear_intercept);
            myFunc.push_back(functionLinear_intercept);

            std::vector <double> myParam = interpolationSettings.getProxy(i)->getFittingParametersRange();
            unsigned int nrParam = unsigned(myParam.size() / 2);

            if (nrParam == 0)
            {
                errorStr = "Missing fitting parameters for proxy: " + interpolationSettings.getProxy(i)->getName();
                return false;
            }

            double min_,max_;
            std::vector <double> proxyParamMin;
            std::vector <double> proxyParamMax;
            std::vector <double> proxyParamDelta;
            std::vector <double> proxyParamFirstGuess;

            for (unsigned j=0; j < nrParam; j++)
            {
                min_ = myParam[j];
                max_ = myParam[nrParam+j];
                proxyParamMin.push_back(min_);
                proxyParamMax.push_back(max_);
                proxyParamDelta.push_back((max_ - min_) / RATIO_DELTA);
                proxyParamFirstGuess.push_back((max_ + min_) / 2);
            }
            paramMin.push_back(proxyParamMin);
            paramMax.push_back(proxyParamMax);
            paramDelta.push_back(proxyParamDelta);
            paramFirstGuess.push_back(proxyParamFirstGuess);
        }
    }
    return myFunc.size() > 0;
}


/*
std::vector <double> getfittingParameters(Crit3DProxyCombination myCombination, Crit3DInterpolationSettings &interpolationSettings, std::vector <double> paramOut, unsigned pos)
{
    std::vector <double> myParam;
    unsigned i,j,index;

    index=0;
    for (i=0; i < myCombination.getProxySize(); i++)
        if (myCombination.isProxyActive(i))
        {
            if (getProxyPragaName(interpolationSettings.getProxy(i)->getName()) == proxyHeight)
            {
                if (i == pos)
                    for (j=0; j<5; j++)
                        myParam.push_back(paramOut[index+j]);

                index+=5;
            }
            else
            {
                if (i == pos) myParam.push_back(paramOut[index]);
                index++;
            }
        }

    return myParam;
}
*/


bool macroAreaDetrending(const Crit3DMacroArea &myArea, meteoVariable myVar,
                         Crit3DInterpolationSettings &interpolationSettings, Crit3DMeteoSettings* meteoSettings,
                         const std::vector<Crit3DMeteoPoint> &meteoPoints,
                         const std::vector <Crit3DInterpolationDataPoint> &interpolationPoints,
                         std::vector <Crit3DInterpolationDataPoint> &subsetInterpolationPoints, int elevationPos)
{
    // take the parameters+combination for that area
    interpolationSettings.setFittingParameters(myArea.getParameters());
    interpolationSettings.setCurrentCombination(myArea.getCombination());

    // find the fitting functions vector based on the length of the parameters vector for every proxy
    std::vector<std::function<double (double, std::vector<double> &)> > fittingFunction;

    for (int l = 0; l < (int)myArea.getParameters().size(); l++)
    {
        if (myArea.getParameters()[l].size() == 2)
            fittingFunction.push_back(functionLinear_intercept);
        else if (myArea.getParameters()[l].size() == 4)
            fittingFunction.push_back(lapseRatePiecewise_two);
        else if (myArea.getParameters()[l].size() == 5)
            fittingFunction.push_back(lapseRatePiecewise_three);
        else if (myArea.getParameters()[l].size() == 6)
            fittingFunction.push_back(lapseRatePiecewise_three_free);
    }

    interpolationSettings.setFittingFunction(fittingFunction);

    // create vector of macro area interpolation points
    std::vector<int> areaMeteoPointsIndex = myArea.getMeteoPoints();
    std::size_t areaMeteoPointsNr = areaMeteoPointsIndex.size();
    subsetInterpolationPoints.clear();
    subsetInterpolationPoints.reserve(areaMeteoPointsNr);

    for (std::size_t l = 0; l < areaMeteoPointsNr; ++l)
    {
        for (std::size_t k = 0; k < interpolationPoints.size(); ++k)
        {
            if (interpolationPoints[k].index == areaMeteoPointsIndex[l])
            {
                subsetInterpolationPoints.push_back(interpolationPoints[k]);
            }
        }
    }

    // detrending
    if (elevationPos != NODATA && myArea.getCombination().isProxyActive(elevationPos) && myArea.getCombination().isProxySignificant(elevationPos))
    {
        detrendingElevation(elevationPos, subsetInterpolationPoints, interpolationSettings);
    }

    detrendingOtherProxies(elevationPos, subsetInterpolationPoints, interpolationSettings);

    if (interpolationSettings.getUseTD() && getUseTdVar(myVar))
    {
        std::vector<Crit3DMeteoPoint> myMeteoPoints(areaMeteoPointsNr);
        for (std::size_t i = 0; i < areaMeteoPointsNr; i++)
        {
            myMeteoPoints[i] = meteoPoints[areaMeteoPointsIndex[i]];
        }

        topographicDistanceOptimize(myVar, myMeteoPoints, subsetInterpolationPoints, interpolationSettings, meteoSettings);

        for (std::size_t i = 0; i < areaMeteoPointsNr; i++)
        {
            myMeteoPoints[i].clear();
        }
        myMeteoPoints.clear();
    }

    return true;
}


bool multipleDetrendingMain(std::vector <Crit3DInterpolationDataPoint> &myPoints,
                            Crit3DInterpolationSettings &interpolationSettings, meteoVariable myVar, std::string &errorStr)
{
    interpolationSettings.setCurrentCombination(interpolationSettings.getSelectedCombination());
    interpolationSettings.clearFitting();

    int elevationPos = NODATA;
    for (unsigned int pos=0; pos < interpolationSettings.getCurrentCombination().getProxySize(); pos++)
    {
        if (getProxyPragaName(interpolationSettings.getProxy(pos)->getName()) == proxyHeight)
            elevationPos = pos;
    }

    if (elevationPos != NODATA && interpolationSettings.getCurrentCombination().isProxyActive(elevationPos))
    {
        if (!multipleDetrendingElevationFitting(elevationPos, myPoints, interpolationSettings, myVar, errorStr, true))
            return false;

        if (interpolationSettings.getCurrentCombination().isProxySignificant(elevationPos)) detrendingElevation(elevationPos, myPoints, interpolationSettings);
    }

    if (!multipleDetrendingOtherProxiesFitting(elevationPos, myPoints, interpolationSettings, myVar, errorStr))
        return false;

    detrendingOtherProxies(elevationPos, myPoints, interpolationSettings);

    return true;
}


bool multipleDetrendingElevationFitting(int elevationPos, std::vector <Crit3DInterpolationDataPoint> &myPoints,
                                 Crit3DInterpolationSettings &interpolationSettings, meteoVariable myVar, std::string &errorStr, bool isWeighted)
{
    if (elevationPos == int(NODATA))
        return true;

    interpolationSettings.getProxy(elevationPos)->setRegressionR2(NODATA);

    if (! getUseDetrendingVar(myVar))
        return true;

    // find points with valid elevation and role
    std::vector <Crit3DInterpolationDataPoint> elevationPoints = myPoints;
    vector<Crit3DInterpolationDataPoint>::iterator it = elevationPoints.begin();
    while (it != elevationPoints.end())
    {
        if (! checkLapseRateCode(it->lapseRateCode, interpolationSettings.getUseLapseRateCode(), true)
            || it->getProxyValue(elevationPos) == NODATA)
            it = elevationPoints.erase(it);
        else
            it++;
    }

    // proxy spatial variability and minimum points number for local detrending
    bool isValid = false;
    double avg, stdDev;

    isValid = proxyValidity(elevationPoints, elevationPos, interpolationSettings.getProxy(elevationPos)->getStdDevThreshold(), avg, stdDev);
    if (interpolationSettings.getUseLocalDetrending()) isValid = (isValid && elevationPoints.size() >= unsigned(interpolationSettings.getMinPointsLocalDetrending()));

    interpolationSettings.setSignificantCurrentCombination(elevationPos, isValid);

    if (! isValid) return true;

    // filling vectors
    std::vector <double> predictors;
    std::vector <double> predictands;
    std::vector <double> weights;

    unsigned i;
    for (i=0; i < elevationPoints.size(); i++)
    {
        predictors.push_back(elevationPoints[i].getProxyValue(elevationPos));
        predictands.push_back(elevationPoints[i].value);
        if (elevationPoints[i].regressionWeight != NODATA)
            weights.push_back(elevationPoints[i].regressionWeight);
        else weights.push_back(1);
    }

    std::vector<double> parametersMin;
    std::vector<double> parametersMax;
    std::vector<double> parametersDelta;
    std::vector<double> parameters;
    std::vector<double> stepSize;
    int numSteps = 15;
    std::function<double(double, std::vector<double>&)> myFunc;


    if (! setFittingParameters_elevation(elevationPos, interpolationSettings, myFunc, parametersMin, parametersMax,
                                        parametersDelta, parameters, stepSize, numSteps, errorStr))
    {
        errorStr = "couldn't prepare the fitting parameters for proxy: elevation.";
        return false;
    }

    std::vector<std::vector<double>> firstGuessCombinations = interpolationSettings.getProxy(elevationPos)->getFirstGuessCombinations();

    // multiple non linear fitting
    double R2 = NODATA;
    if (isWeighted)
    {
        R2 = interpolation::bestFittingMarquardt_nDimension(*(myFunc.target<double(*)(double, std::vector<double>&)>()), 4, parametersMin, parametersMax, parameters, parametersDelta,
                                                                  1000, 0.002, 0.005, predictors, predictands, weights,firstGuessCombinations);
    }
    else
    {
        R2 = interpolation::bestFittingMarquardt_nDimension(*(myFunc.target<double(*)(double, std::vector<double>&)>()), 4, parametersMin, parametersMax, parameters, parametersDelta,
                                                                  1000, 0.002, 0.005, predictors, predictands,firstGuessCombinations);
    }

    interpolationSettings.getProxy(elevationPos)->setRegressionR2(float(R2));

    // TODO: alcuni parametri (ad es frazione urbana) potrebbero avere zero come valore valido
    if (!isEqual(R2, NODATA) && !hasVectorNoDataOrZero(parameters))
    {
        // function and parameters are registered together, so the two vectors stay aligned
        interpolationSettings.addFittingFunction(myFunc);

        std::vector<std::vector<double>> newParameters;
        newParameters.push_back(parameters);
        interpolationSettings.addFittingParameters(newParameters);
    }
    else
    {
        Crit3DProxyCombination myCombination = interpolationSettings.getCurrentCombination();
        myCombination.setProxySignificant(elevationPos, false);
        interpolationSettings.setCurrentCombination(myCombination);
    }

    return true;
}


void detrendingElevation(int elevationPos, std::vector <Crit3DInterpolationDataPoint> &myPoints,
                         Crit3DInterpolationSettings &interpolationSettings)
{
    if (interpolationSettings.getFittingFunction().empty()
        || interpolationSettings.getFittingParameters().empty())
        return;

    std::function<double(double, std::vector<double>&)> myFunc = interpolationSettings.getFittingFunction().front();
    std::vector <double> parameters = interpolationSettings.getFittingParameters().front();

    // points without elevation cannot be detrended: remove them
    // (a NODATA value would be interpolated as a real value)
    myPoints.erase(std::remove_if(myPoints.begin(), myPoints.end(),
                                  [elevationPos](const Crit3DInterpolationDataPoint &p)
                                  { return isEqual(p.getProxyValue(elevationPos), NODATA); }),
                   myPoints.end());

    for (Crit3DInterpolationDataPoint &point : myPoints)
    {
        const float elevation = point.getProxyValue(elevationPos);
        point.value -= float(myFunc(elevation, parameters));
    }
}


bool multipleDetrendingOtherProxiesFitting(int elevationPos, std::vector <Crit3DInterpolationDataPoint> &myPoints,
                        Crit3DInterpolationSettings &interpolationSettings, meteoVariable myVar, std::string &errorStr)
{
    if (! getUseDetrendingVar(myVar)) return true;

    Crit3DProxyCombination myCombination = interpolationSettings.getCurrentCombination();

    // verify predictors number
    unsigned nrPredictors = 0;
    std::vector <unsigned int> proxyIndex;
    int proxyNr = int(interpolationSettings.getProxyNr());
    for (int pos=0; pos < proxyNr; pos++)
    {
        if (pos != elevationPos && myCombination.isProxyActive(pos))
        {
            interpolationSettings.setSignificantCurrentCombination(pos, false);
            proxyIndex.push_back(pos);
            nrPredictors++;
        }
    }

    if (nrPredictors == 0) return true;

    //lapse rate code
    std::vector <Crit3DInterpolationDataPoint> othersPoints = myPoints;
    vector<Crit3DInterpolationDataPoint>::iterator it = othersPoints.begin();
    while (it != othersPoints.end())
    {
        if (!checkLapseRateCode(it->lapseRateCode, interpolationSettings.getUseLapseRateCode(), false))
            it = othersPoints.erase(it);
        else
            it++;
    }

    // proxy spatial variability (1st step)
    // this is done before check of incomplete to keep as many points as possible
    unsigned validNr;
    validNr = 0;
    double avg, stdDev;

    for (int pos=0; pos < proxyNr; pos++)
    {
        if (pos != elevationPos && myCombination.isProxyActive(pos))
        {
            if (proxyValidity(othersPoints, pos, interpolationSettings.getProxy(pos)->getStdDevThreshold(), avg, stdDev))
            {
                interpolationSettings.setSignificantCurrentCombination(pos, true);
                validNr++;
            }
            else
            {
                interpolationSettings.setSignificantCurrentCombination(pos, false);
            }
        }
    }

    if (validNr == 0) return true;

    // exclude points with incomplete proxies
    it = myPoints.begin();
    while (it != myPoints.end())
    {
        bool isValid = true;

        for (int pos=0; pos < proxyNr; pos++)
        {
            if (pos != elevationPos && myCombination.isProxyActive(pos)
                && interpolationSettings.getCurrentCombination().isProxySignificant(pos))
            {
                const float proxyValue = it->getProxyValue(pos);
                if (isEqual(proxyValue, NODATA))
                {
                    isValid = false;
                    break;
                }
            }
        }

        if (!isValid)
        {
            it = myPoints.erase(it);
        }
        else
            it++;
    }

    it = othersPoints.begin();
    while (it != othersPoints.end())
    {
        bool isValid = true;
        for (int pos=0; pos < proxyNr; pos++)
            if (pos != elevationPos && myCombination.isProxyActive(pos) && interpolationSettings.getCurrentCombination().isProxySignificant(pos))
            {
                const float proxyValue = it->getProxyValue(pos);
                if (isEqual(proxyValue, NODATA))
                {
                    isValid = false;
                    break;
                }
            }

        if (! isValid)
        {
            it = othersPoints.erase(it);
        }
        else {
            it++;
        }
    }

    // proxy spatial variability (2nd step)
    // to be done because we might have excluded some points
    validNr = 0;
    for (int pos=0; pos < proxyNr; pos++)
    {
        if (pos != elevationPos && myCombination.isProxyActive(pos))
        {
            if (proxyValidity(othersPoints, pos, interpolationSettings.getProxy(pos)->getStdDevThreshold(), avg, stdDev))
            {
                interpolationSettings.setSignificantCurrentCombination(pos, true);
                validNr++;
            }
            else
            {
                interpolationSettings.setSignificantCurrentCombination(pos, false);
            }
        }
    }

    if (validNr == 0) return true;

    // filling vectors
    std::vector <double> rowPredictors;
    std::vector <std::vector <double>> predictors;
    std::vector <double> predictands;
    std::vector <double> weights;

    for (size_t i=0; i < othersPoints.size(); i++)
    {
        rowPredictors.clear();
        for (int pos=0; pos < proxyNr; pos++)
            if (pos != elevationPos && myCombination.isProxyActive(pos) && interpolationSettings.getCurrentCombination().isProxySignificant(pos))
            {
                const float proxyValue = othersPoints[i].getProxyValue(pos);
                rowPredictors.push_back(proxyValue);
            }

        predictors.push_back(rowPredictors);
        predictands.push_back(othersPoints[i].value);
        if (!isEqual(othersPoints[i].regressionWeight, NODATA))
            weights.push_back(othersPoints[i].regressionWeight);
        else
            weights.push_back(1);
    }

    if (interpolationSettings.getUseLocalDetrending() && int(othersPoints.size()) < interpolationSettings.getMinPointsLocalDetrending())
    {
        for (int pos = 0; pos < proxyNr; pos++)
        {
            if (pos != elevationPos)
            {
                interpolationSettings.setSignificantCurrentCombination(pos, false);
            }
        }

        return true;
    }

    std::vector <std::vector<double>> parametersMin;
    std::vector <std::vector<double>> parametersMax;
    std::vector <std::vector<double>> parametersDelta;
    std::vector <std::vector<double>> parameters;
    std::vector<std::function<double(double, std::vector<double>&)>> myFunc;

    if (! setFittingParameters_otherProxies(elevationPos, interpolationSettings, myFunc, parametersMin, parametersMax,
                                 parametersDelta, parameters, errorStr))
        return false;


    // multilinear fitting
    interpolation::bestFittingMarquardt_nDimension(&functionSum, myFunc, parametersMin, parametersMax, parameters, parametersDelta,
                                                   100, 0.005, predictors, predictands, weights);


    interpolationSettings.addFittingParameters(parameters);

    return true;
}

void detrendingOtherProxies(int elevationPos, std::vector<Crit3DInterpolationDataPoint> &myPoints, Crit3DInterpolationSettings &interpolationSettings)
{
    std::vector <double> proxyValues;
    double proxyValue;

    std::vector<std::function<double(double, std::vector<double>&)>> myFunc = interpolationSettings.getFittingFunction();
    std::vector<std::vector<double>> parameters = interpolationSettings.getFittingParameters();

    if (parameters.empty()) return;

    //if height was significative and height function/parameters are present, delete them
    if (parameters.front().size() > 2)
    {
        parameters.erase(parameters.begin());
        myFunc.erase(myFunc.begin());
    }

    //if no other proxies are active/significant, return
    if (parameters.empty()) return;

    std::vector<std::vector<double>> fullParameters = parameters;
    std::vector<std::function<double(double, std::vector<double>&)>> fullFunc = myFunc;
    bool proxyComplete = true;

    // detrending
    float detrendValue;
    vector<Crit3DInterpolationDataPoint>::iterator it = myPoints.begin();
    while (it != myPoints.end())
    {
        proxyValues.clear();
        proxyComplete = true;

        for (int pos=0; pos < int(interpolationSettings.getProxyNr()); pos++)
        {
            if (pos != elevationPos && interpolationSettings.getCurrentCombination().isProxyActive(pos) &&
                interpolationSettings.getCurrentCombination().isProxySignificant(pos) &&
                proxyComplete)
            {
                proxyValue = it->getProxyValue(pos);
                if (! isEqual(proxyValue, NODATA))
                    proxyValues.push_back(double(proxyValue));
                else
                {

                    //parameters.erase(parameters.begin()+proxyValues.size());
                    //myFunc.erase(myFunc.begin()+proxyValues.size());
                    proxyComplete = false;
                }
            }
        }

        if (proxyComplete)
        {
            detrendValue = float(functionSum(myFunc, proxyValues, parameters));
            it->value -= detrendValue;
            it++;
        }
        else it = myPoints.erase(it);

        myFunc = fullFunc;
        parameters = fullParameters;

    }
}


bool glocalDetrendingFitting(const std::vector<Crit3DInterpolationDataPoint> &myPoints,
                             Crit3DInterpolationSettings &interpolationSettings,  meteoVariable myVar, std::string& errorStr)
{
    std::vector<Crit3DMacroArea> macroAreas = interpolationSettings.getMacroAreas();
    int areasNr = int(macroAreas.size());
    int i = 0;

    int elevationPos = NODATA;
    for (unsigned int pos=0; pos < interpolationSettings.getSelectedCombination().getProxySize(); pos++)
    {
        if (getProxyPragaName(interpolationSettings.getProxy(pos)->getName()) == proxyHeight)
            elevationPos = pos;
    }

    //create the subset of points starting from the meteopoints vector saved in every macro area
    for (i = 0; i < areasNr; i++) //ATTENZIONE INDICI ?
    {
        std::vector<int> temp = macroAreas[i].getMeteoPoints();
        if (! temp.empty())
        {
            std::vector<Crit3DInterpolationDataPoint> subsetPoints;
            for (unsigned int l = 0; l < temp.size(); l++)
            {

                for (unsigned int k = 0; k < myPoints.size(); k++)
                    if (myPoints[k].index == temp[l])
                    {
                        subsetPoints.push_back(myPoints[k]);
                        break;
                    }
            }

            interpolationSettings.setCurrentCombination(interpolationSettings.getSelectedCombination());
            interpolationSettings.clearFitting();

            //fitting and elevation detrending (necessary for the fitting of other proxies)
            if (elevationPos != NODATA && interpolationSettings.getSelectedCombination().isProxyActive(elevationPos))
            {
                if (!multipleDetrendingElevationFitting(elevationPos, subsetPoints, interpolationSettings, myVar, errorStr, false)) return false;
                if (interpolationSettings.getCurrentCombination().isProxySignificant(elevationPos)) detrendingElevation(elevationPos, subsetPoints, interpolationSettings);
            }
            if (!multipleDetrendingOtherProxiesFitting(elevationPos, subsetPoints, interpolationSettings, myVar, errorStr))
                return false;

            //save parameters and combination in the macro area
            macroAreas[i].setParameters(interpolationSettings.getFittingParameters());
            macroAreas[i].setCombination(interpolationSettings.getCurrentCombination());
        }
    }

    //update macro areas in settings
    interpolationSettings.setMacroAreas(macroAreas);
    return true;
}


// This function search the bestKh (minimum residual error) by means of golden section method
double goldenSectionSearch(meteoVariable myVar, std::vector<Crit3DMeteoPoint> &meteoPoints,
                            const std::vector <Crit3DInterpolationDataPoint> &interpolationPoints,
                            Crit3DInterpolationSettings &interpolationSettings,
                            Crit3DMeteoSettings* meteoSettings, double a, double b)
{
    auto f = [&](double kh)
    {
        double e = getResidualError(myVar, meteoPoints, interpolationPoints,
                                    interpolationSettings, meteoSettings, kh);
        return isEqual(e, NODATA) ? std::numeric_limits<double>::max() : e;
    };

    double x1 = b - (b - a) / GOLDEN_SECTION;
    double x2 = a + (b - a) / GOLDEN_SECTION;

    const double FAILED = std::numeric_limits<double>::max();

    double f1 = f(x1), f2 = f(x2);
    bool anyValid = (f1 < FAILED) || (f2 < FAILED);

    if (f1 < FAILED) interpolationSettings.addToKhSeries(x1, f1);
    if (f2 < FAILED) interpolationSettings.addToKhSeries(x2, f2);

    const double tolerance = 1.0;
    for (int counter = 0; counter < 100 && std::fabs(b - a) > tolerance; ++counter)
    {
        if (f1 < f2)
        {
            b = x2; x2 = x1; f2 = f1;
            x1 = b - (b - a) / GOLDEN_SECTION;
            f1 = f(x1);

            if (f1 < FAILED)
            {
                anyValid = true;
                interpolationSettings.addToKhSeries(x1, f1);
            }
        }
        else
        {
            a = x1; x1 = x2; f1 = f2;
            x2 = a + (b - a) / GOLDEN_SECTION;
            f2 = f(x2);
            if (f2 < FAILED)
            {
                anyValid = true;
                interpolationSettings.addToKhSeries(x2, f2);
            }
        }
    }

    // if every evaluation failed, do not trust the search: fall back to Euclidean distance (kh = 0)
    if (! anyValid)
        return 0;

    return (a + b) / 2;
}


// if computeResiduals fails: return NODATA
double getResidualError(meteoVariable myVar, std::vector<Crit3DMeteoPoint> &meteoPoints,
                                           const std::vector <Crit3DInterpolationDataPoint> &interpolationPoints,
                                           Crit3DInterpolationSettings &interpolationSettings,
                                           Crit3DMeteoSettings* meteoSettings, double khFloat)
{
    float avgError = NODATA;

    interpolationSettings.setTopoDist_Kh(khFloat);
    if (computeResiduals(myVar, meteoPoints, interpolationPoints, interpolationSettings, meteoSettings, true, true))
    {
        avgError = computeErrorCrossValidation(meteoPoints);
    }

    return avgError;
}


void topographicDistanceOptimize(meteoVariable myVar, std::vector<Crit3DMeteoPoint> &meteoPoints,
                                 const std::vector<Crit3DInterpolationDataPoint> &interpolationPoints,
                                 Crit3DInterpolationSettings &interpolationSettings, Crit3DMeteoSettings* meteoSettings)
{
    interpolationSettings.initializeKhSeries();

    const double khMin = 0;
    const double khMax = interpolationSettings.getTopoDist_maxKh();

    const double bestKh = goldenSectionSearch(myVar, meteoPoints, interpolationPoints, interpolationSettings, meteoSettings, khMin, khMax);

    interpolationSettings.setTopoDist_Kh(bestKh);
}


/*!
 * Evaluates every combination of proxies (and thermal inversion) by cross-validation and applies the best one to outInterpolationPoints.
 * Return false if no combination produced a valid error: in this case outInterpolationPoints is NOT modified
 * and the caller must choose a fallback.
 * Note: the topographic distance Kh left in the settings is the one of the last evaluated combination,
 * the caller must run topographicDistanceOptimize again on the detrended points (see preInterpolation)
 */
bool optimalDetrending(meteoVariable myVar, std::vector<Crit3DMeteoPoint> &meteoPoints,
                       std::vector<Crit3DInterpolationDataPoint> &outInterpolationPoints,
                       Crit3DInterpolationSettings &interpolationSettings, Crit3DMeteoSettings* meteoSettings,
                       Crit3DClimateParameters* climateParameters, const Crit3DTime &myTime)
{
    std::vector <Crit3DInterpolationDataPoint> interpolationPoints;

    const int nrCombination = int(pow(2, double(interpolationSettings.getProxyNr()) + 1));

    bool isBestFound = false;
    float minError = NODATA;
    Crit3DProxyCombination myCombination, bestCombination;

    for (int i=0; i < nrCombination; i++)
    {
        if (! interpolationSettings.getCombination(i, myCombination))
            continue;

        passDataToInterpolation(meteoPoints, interpolationPoints, interpolationSettings);
        detrending(interpolationPoints, myCombination, interpolationSettings, climateParameters, myVar, myTime);

        if (interpolationSettings.getUseTD() && getUseTdVar(myVar))
            topographicDistanceOptimize(myVar, meteoPoints, interpolationPoints, interpolationSettings, meteoSettings);

        if (computeResiduals(myVar, meteoPoints, interpolationPoints, interpolationSettings, meteoSettings,
                             interpolationSettings.getUseExcludeStationsOutsideDEM(), true))
        {
            // NODATA if there are no valid residuals
            float avgError = computeErrorCrossValidation(meteoPoints);

            if (! isEqual(avgError, NODATA) && (! isBestFound || avgError < minError))
            {
                isBestFound = true;
                minError = avgError;
                bestCombination = myCombination;
            }
        }
    }

    if (! isBestFound)
        return false;

    passDataToInterpolation(meteoPoints, outInterpolationPoints, interpolationSettings);
    detrending(outInterpolationPoints, bestCombination, interpolationSettings, climateParameters, myVar, myTime);

    return true;
}


bool preInterpolation(std::vector<Crit3DInterpolationDataPoint> &myPoints,
                      Crit3DInterpolationSettings &interpolationSettings,
                      Crit3DMeteoSettings* meteoSettings, Crit3DClimateParameters* climateParameters,
                      std::vector<Crit3DMeteoPoint> &meteoPoints,
                      meteoVariable myVar, Crit3DTime myTime, std::string &errorStr)
{
    if (myVar == precipitation || myVar == dailyPrecipitation)
    {
        if (meteoSettings == nullptr)
        {
            errorStr = "Missing meteo settings (rainfall threshold).";
            return false;
        }

        int nrValidPrec;
        if (checkPrecipitationZero(myPoints, meteoSettings->getRainfallThreshold(), nrValidPrec))
        {
            interpolationSettings.setPrecipitationAllZero(true);
            return true;
        }
        else
        {
            interpolationSettings.setPrecipitationAllZero(false);
        }
    }

    if (getUseDetrendingVar(myVar))
    {
        if (interpolationSettings.getUseMultipleDetrending())
        {
            if (! interpolationSettings.getUseLocalDetrending())
                setMultipleDetrendingHeightTemperatureRange(interpolationSettings);

            if (interpolationSettings.getUseGlocalDetrending())
            {
                // on failure the macro areas in the settings would keep the parameters of a previous run
                if (! glocalDetrendingFitting(myPoints, interpolationSettings, myVar, errorStr))
                    return false;
            }
            else
            {
                if (! multipleDetrendingMain(myPoints, interpolationSettings, myVar, errorStr)) return false;
            }
        }
        else
        {
            if (interpolationSettings.getUseBestDetrending())
            {
                if (! optimalDetrending(myVar, meteoPoints, myPoints, interpolationSettings, meteoSettings, climateParameters, myTime))
                {
                    // no valid combination: use the one selected by the user
                    detrending(myPoints, interpolationSettings.getSelectedCombination(), interpolationSettings,
                               climateParameters, myVar, myTime);
                }
            }
            else
            {
                detrending(myPoints, interpolationSettings.getSelectedCombination(), interpolationSettings,
                           climateParameters, myVar, myTime);
            }
        }
    }

    if (interpolationSettings.getUseTD() && getUseTdVar(myVar) && ! interpolationSettings.getUseGlocalDetrending())
    {
        topographicDistanceOptimize(myVar, meteoPoints, myPoints, interpolationSettings, meteoSettings);
    }

    return true;
}


float interpolate(const std::vector<Crit3DInterpolationDataPoint>& myPoints, Crit3DInterpolationSettings &interpolationSettings,
                  Crit3DMeteoSettings* meteoSettings, meteoVariable variable, float x, float y, float z,
                  const std::vector<double> &proxyValues, bool excludeSupplemental)
{
    if ((variable == precipitation || variable == dailyPrecipitation) && interpolationSettings.getPrecipitationAllZero())
        return 0.;

    float result = NODATA;

    thread_local std::vector<float> distances;
    computeDistances(variable, myPoints, interpolationSettings, x, y, z, excludeSupplemental, distances);

    if (! interpolationSettings.getUseRetrendOnly())
    {
        if (interpolationSettings.getInterpolationMethod() == idw)
        {
            result = inverseDistanceWeighted(myPoints, distances);
        }
        else if (interpolationSettings.getInterpolationMethod() == shepard)
        {
            result = shepardIdw(myPoints, distances, interpolationSettings, x, y);
        }
        else if (interpolationSettings.getInterpolationMethod() == shepard_modified)
        {
            float radius = NODATA;
            if (interpolationSettings.getUseLocalDetrending()) radius = interpolationSettings.getLocalRadius();
            result = modifiedShepardIdw(myPoints, distances, interpolationSettings, radius, x, y);
        }
    }
    else result = 0;

    if (isEqual(result, NODATA))
        return NODATA;

    if (! interpolationSettings.getUseDoNotRetrend())
    {
        result += retrend(variable, proxyValues, interpolationSettings);
    }

    switch (variable)
    {
    case precipitation: case dailyPrecipitation:
    {
        float rainfallThreshold = DEFAULT_RAINFALL_THRESHOLD;
        if (meteoSettings != nullptr)
            rainfallThreshold = meteoSettings->getRainfallThreshold();

        return (result < rainfallThreshold) ? 0.f : result;
    }

    case airRelHumidity: case dailyAirRelHumidityAvg:
    case dailyAirRelHumidityMin: case dailyAirRelHumidityMax:
        return std::max(0.f, std::min(result, 100.f));

    case dailyAirTemperatureRange: case leafWetness: case dailyLeafWetness:
    case globalIrradiance: case dailyGlobalRadiation: case atmTransmissivity:
    case windScalarIntensity: case windVectorIntensity: case dailyWindScalarIntensityAvg:
    case dailyWindScalarIntensityMax: case dailyWindVectorIntensityAvg:
    case dailyWindVectorIntensityMax: case atmPressure:
        return std::max(result, 0.f);

    default:
        return result;
    }

}


bool getMultipleDetrendingValues(Crit3DInterpolationSettings &interpolationSettings, const std::vector<double> &allProxyValues,
                                std::vector<double> &activeProxyValues,
                                const std::vector< std::function<double(double, std::vector<double>&)> > &myFunc,
                                const std::vector<std::vector<double>> &myParameters)
{
    //this function should be used for multiple detrending only, since it loads the elevation proxy before the others
    const Crit3DProxyCombination &myCombination = interpolationSettings.getCurrentCombination();

    if (allProxyValues.size() != myCombination.getProxySize())
        return false;

    activeProxyValues.clear();
    int elevationPos = NODATA;
    const unsigned heightPos = interpolationSettings.getIndexHeight();     // unsigned(NODATA) if missing

    for (unsigned int i = 0; i < myCombination.getProxySize(); i++)
    {
        if (i == heightPos && myCombination.isProxyActive(i) && myCombination.isProxySignificant(i))
        {
            elevationPos = i;

            if (allProxyValues[i] == NODATA)
            {
                //code for using present proxies only
                //myFunc.erase(myFunc.begin());
                //myParameters.erase(myParameters.begin());

                activeProxyValues.clear();
                return false;
            }
            else
                activeProxyValues.push_back(allProxyValues[i]);
        }
    }

    for (unsigned int i=0; i < myCombination.getProxySize(); i++)
    {
        if (i != unsigned(elevationPos) && myCombination.isProxyActive(i) && myCombination.isProxySignificant(i))
        {
            if (allProxyValues[i] == NODATA)
            {
                //code for using present proxies only
                //myFunc.erase(myFunc.begin()+activeProxyValues.size());
                //myParameters.erase(myParameters.begin()+activeProxyValues.size());

                activeProxyValues.clear();
                return false;
            }
            else
                activeProxyValues.push_back(allProxyValues[i]);
        }
    }

    return (activeProxyValues.size() > 0);
}


bool getProxyValuesXY(float x, float y, Crit3DInterpolationSettings &interpolationSettings, std::vector<double> &myValues)
{
    float myValue;
    gis::Crit3DRasterGrid* proxyGrid;
    bool proxyComplete = true;

    const Crit3DProxyCombination &myCombination = interpolationSettings.getCurrentCombination();

    for (unsigned int i=0; i < interpolationSettings.getProxyNr(); i++)
    {
        myValues[i] = NODATA;

        if (myCombination.isProxyActive(i))
        {
            proxyGrid = interpolationSettings.getProxy(i)->getGrid();
            if (proxyGrid != nullptr && proxyGrid->isLoaded)
            {
                myValue = gis::getValueFromXY(*proxyGrid, x, y);
                if (myValue != proxyGrid->header.flag)
                    myValues[i] = myValue;
                else
                    proxyComplete = false;
            }
        }
    }

    return proxyComplete;
}


bool getSignificantProxyValuesXY(float x, float y, Crit3DInterpolationSettings& interpolationSettings, std::vector<double> &myValues)
{
    float myValue;
    gis::Crit3DRasterGrid* proxyGrid;
    bool proxyComplete = true;

    const Crit3DProxyCombination &myCombination = interpolationSettings.getCurrentCombination();

    for (unsigned int i=0; i < interpolationSettings.getProxyNr(); i++)
    {
        myValues[i] = NODATA;

        if (myCombination.isProxyActive(i) && myCombination.isProxySignificant(i))
        {
            proxyGrid = interpolationSettings.getProxy(i)->getGrid();
            if (proxyGrid != nullptr && proxyGrid->isLoaded)
            {
                myValue = gis::getValueFromXY(*proxyGrid, x, y);
                if (myValue != proxyGrid->header.flag)
                    myValues[i] = myValue;
                else
                    proxyComplete = false;
            }
        }
    }

    return proxyComplete;
}


float getFirstIntervalHeightValue(std::vector <Crit3DInterpolationDataPoint> &myPoints, bool useLapseRateCode)
{
    const float maxPointsZ = getMaxHeight(myPoints, useLapseRateCode);
    const float lowerHeight = getMinHeight(myPoints, useLapseRateCode);
    float higherHeight = lowerHeight;
    float getFirstIntervalHeightValue = NODATA;

    while (isEqual(getFirstIntervalHeightValue, NODATA) && higherHeight < maxPointsZ)
    {
        higherHeight = std::min(higherHeight + 50, maxPointsZ);
        getFirstIntervalHeightValue = findHeightIntervalAvgValue(useLapseRateCode, myPoints,
                                                                 lowerHeight, higherHeight, maxPointsZ);
    }

    return getFirstIntervalHeightValue;
}


bool hasVectorNoDataOrZero(const std::vector <double>& myVector)
{
    bool flag = false;

    for (size_t i = 0; i < myVector.size(); i++)
    {
        if (isEqual(myVector[i], NODATA) || isEqual(myVector[i], 0))
            flag = true;
    }

    return flag;
}
