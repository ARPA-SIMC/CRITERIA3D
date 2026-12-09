/*!
    \file crop.cpp

    \abstract
    Crop development (Crit3DCrop class)

    \authors
    Fausto Tomei        ftomei@arpae.it
    Gabriele Antolini   gantolini@arpe.it
    Antonio Volta       avolta@arpae.it

    \copyright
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
*/


#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <cctype>

#include "commonConstants.h"
#include "crit3dDate.h"
#include "basicMath.h"
#include "crop.h"
#include "soil.h"
#include "root.h"
#include "development.h"


Crit3DCrop::Crit3DCrop() 
{
    this->clear();
}

void Crit3DCrop::clear()
{
    idCrop = "";
    name = "";
    type = BARESOIL;

    roots.clear();

    // crop cycle parameters
    sowingDoy = NODATA;
    doyStartSenescence = NODATA;
    plantCycle = NODATA;
    LAImin = NODATA;
    LAImax = NODATA;
    LAIgrass = NODATA;
    LAIcurve_a = NODATA;
    LAIcurve_b = NODATA;
    thermalThreshold = NODATA;
    upperThermalThreshold = NODATA;
    degreeDaysIncrease = NODATA;
    degreeDaysDecrease = NODATA;
    degreeDaysEmergence = NODATA;

    // water need parameters
    kcMax  = NODATA;
    psiLeaf = NODATA;
    stressTolerance = NODATA;
    fRAW = NODATA;

    // irrigation parameters
    irrigationShift = NODATA;
    irrigationVolume = NODATA;
    degreeDaysStartIrrigation = NODATA;
    degreeDaysEndIrrigation = NODATA;
    doyStartIrrigation = NODATA;
    doyEndIrrigation = NODATA;
    maxSurfacePuddle = NODATA;

    // state variables
    degreeDays = NODATA;
    LAIstartSenescence = NODATA;
    daysSinceIrrigation = NODATA;

    // other variables
    isLiving = false;
    isEmerged = false;

    LAI = NODATA;
    LAIpreviousDay = NODATA;

    layerTranspiration.clear();
    isLayerStressed.clear();
}


void Crit3DCrop::initialize(double latitude, unsigned int nrLayers, double totalSoilDepth, int currentDoy)
{
    // initialize vector
    roots.rootDensity.assign(nrLayers, 0.0);
    layerTranspiration.assign(nrLayers, 0.0);
    isLayerStressed.assign(nrLayers, false);

    // initialize root depth
    roots.rootDepth = 0;
    roots.currentRootLength = 0;

    if (isBareSoil())
    {
        roots.rootDepthMax = 0;
        roots.actualRootDepthMax = 0;
    }
    else
    {
        if (totalSoilDepth == 0 || isEqual(totalSoilDepth, NODATA) || roots.rootDepthMax <= totalSoilDepth)
        {
            roots.actualRootDepthMax = roots.rootDepthMax;
        }
        else
        {
            roots.actualRootDepthMax = totalSoilDepth;
        }
    }

    degreeDays = 0;

    if (latitude > 0)
    {
        doyStartSenescence = 305;
    }
    else
    {
        doyStartSenescence = 120;
    }

    // check if the crop is living
    if (isSowingCrop())
    {
        isLiving = isInsideTypicalCycle(currentDoy);
    }
    else
    {
        isLiving = !isBareSoil();
    }

    resetCrop(nrLayers);
}


double Crit3DCrop::getDailyDegreeIncrease(double tmin, double tmax, degreeDaysMethodType ddMethod) const
{
    if (isEqual(tmin, NODATA) || isEqual(tmax, NODATA) || isEqual(thermalThreshold, NODATA))
        return NODATA;

    if (ddMethod == DD_SINGLE_SINE)
        return getDegreeDaysSingleSine(tmin, tmax, thermalThreshold, upperThermalThreshold);
    else
        // default
        return getDegreeDaysAverage(tmin, tmax, thermalThreshold, upperThermalThreshold);
}


/*!
 * \brief getDegreeDaysAverage
 * average method with horizontal cut-off: tmin and tmax are limited to tUpper
 * \param tUpper   [°C] upper threshold (NODATA: no cut-off)
 * \return degree days [°C day]
 */
double getDegreeDaysAverage(double tmin, double tmax, double tBase, double tUpper)
{
    if (! isEqual(tUpper, NODATA))
    {
        tmin = std::min(tmin, tUpper);
        tmax = std::min(tmax, tUpper);
    }

    return std::max((tmin + tmax) * 0.5 - tBase, 0.0);
}


/*!
 * \brief getDegreeDaysSingleSine
 * daily temperature is a sine curve between tmin and tmax; degree days are the
 * area between the curve and tBase, with horizontal cut-off at tUpper.
 * Unlike the average method, it accumulates degree days also when tmin < tBase < tmax
 * (spring and autumn), and it cuts only the hours above tUpper.
 * \ref Baskerville G.L., Emin P., 1969. Rapid estimation of heat accumulation from
 * maximum and minimum temperatures. Ecology 50: 514-517.
 * \ref UC IPM, Degree-days: single sine method, horizontal cut-off
 * \param tUpper   [°C] upper threshold (NODATA: no cut-off)
 * \return degree days [°C day]
 */
double getDegreeDaysSingleSine(double tmin, double tmax, double tBase, double tUpper)
{
    if (tmin > tmax)
        std::swap(tmin, tmax);

    const bool isUpper = ! isEqual(tUpper, NODATA) && tUpper > tBase;

    // whole day below the base threshold
    if (tmax <= tBase)
        return 0.0;

    // whole day above the upper threshold
    if (isUpper && tmin >= tUpper)
        return tUpper - tBase;

    const double mean = (tmax + tmin) * 0.5;
    const double amplitude = (tmax - tmin) * 0.5;

    const bool isLowerCrossed = (tmin < tBase);
    const bool isUpperCrossed = isUpper && (tmax > tUpper);

    // whole day between the thresholds
    if (! isLowerCrossed && ! isUpperCrossed)
        return mean - tBase;

    // here amplitude > 0: at least one threshold is crossed
    const double halfPi = PI * 0.5;
    double degreeDays;

    if (isLowerCrossed && ! isUpperCrossed)
    {
        const double theta1 = std::asin((tBase - mean) / amplitude);
        degreeDays = ((mean - tBase) * (halfPi - theta1) + amplitude * std::cos(theta1)) / PI;
    }
    else if (! isLowerCrossed && isUpperCrossed)
    {
        const double theta2 = std::asin((tUpper - mean) / amplitude);
        degreeDays = ((mean - tBase) * (theta2 + halfPi) + (tUpper - tBase) * (halfPi - theta2)
                      - amplitude * std::cos(theta2)) / PI;
    }
    else
    {
        const double theta1 = std::asin((tBase - mean) / amplitude);
        const double theta2 = std::asin((tUpper - mean) / amplitude);
        degreeDays = ((mean - tBase) * (theta2 - theta1) + amplitude * (std::cos(theta1) - std::cos(theta2))
                      + (tUpper - tBase) * (halfPi - theta2)) / PI;
    }

    return std::max(degreeDays, 0.0);
}


double Crit3DCrop::getSimpleLAI(double degreeDays, double latitude, int currentDoy) const
{
    double currentLAI = 0;

    if (isSowingCrop())
    {
        if (degreeDays < degreeDaysEmergence)
        {
            currentLAI = 0;
        }
        else
        {
            degreeDays -= degreeDaysEmergence;
            currentLAI = computeLAI(degreeDays);
        }
    }
    else
    {
        if (degreeDays > 0)
            currentLAI = computeLAI(degreeDays);
        else
            currentLAI = LAImin;

        if (type == TREE)
        {
            // local value: it does not depend on initialize()
            const bool isNorth = (latitude > 0);
            const int doyStartLeafFall = isNorth ? 305 : 120;

            bool isLeafFall = (currentDoy >= doyStartLeafFall);
            if (! isNorth)
            {
                // includes 30 June in leap years (reset is on 1 July, see needReset)
                isLeafFall = isLeafFall && (currentDoy <= 182);
            }

            if (isLeafFall)
            {
                currentLAI = leafDevelopment::getLAISenescence(LAImin, LAImax*0.75, currentDoy - doyStartLeafFall);
            }

            currentLAI += LAIgrass;
        }
    }

    return currentLAI;
}


/*!
* \brief computeLAI
* \param degreeDays [°C] after emergence
* \return Leaf Area Index [m2 m-2]
*/
double Crit3DCrop::computeLAI(double degreeDays) const
{
    if (degreeDays <= degreeDaysIncrease)
    {
        /*! increasing curve */
        const double exponent = LAIcurve_a + LAIcurve_b * degreeDays;

        return LAImin + (LAImax - LAImin) / (1.0 + std::exp(exponent));
    }
    else
    {
        /*! decreasing curve */
        constexpr double n4 = 4.0;
        const double c4 = (type == TREE) ? 15.0 : 9.0;

        /*! real maximum LAI */
        const double maxExponent = LAIcurve_a + LAIcurve_b * degreeDaysIncrease;
        const double maxLai = LAImin + (LAImax - LAImin) / (1.0 + std::exp(maxExponent));

        const double ddSenescence = (degreeDays - degreeDaysIncrease) / std::max(degreeDaysDecrease, 1.0);

        return LAImin + (maxLai - LAImin) / (1.0 + pow(10.0 * ddSenescence / c4, n4));
    }
}


bool Crit3DCrop::updateLAI(double latitude, unsigned int nrLayers, int currentDoy)
{
    double myLai = 0.0;
    double degreeDaysLai = 0.0;

    if (isSowingCrop())
    {
        // =========================
        // SOWN CROPS
        // =========================
        if (! isEmerged)
        {
            if (degreeDays < degreeDaysEmergence || getDaysFromSowing(currentDoy) < MIN_EMERGENCE_DAYS)
            {
                LAIpreviousDay = 0.0;
                LAI = 0.0;
                return true;
            }

            isEmerged = true;
        }

        degreeDaysLai = degreeDays - degreeDaysEmergence;

        if (degreeDaysLai >= 0)
        {
            myLai = computeLAI(degreeDaysLai);
        }
    }
    else
    {
        // =========================
        // NON SOWN CROPS (grass, trees, etc.)
        // =========================
        if (type == GRASS)
        {
            if (degreeDays >= degreeDaysIncrease)
            {
                int oldDaysSinceIrr = daysSinceIrrigation;
                resetCrop(nrLayers);
                daysSinceIrrigation = oldDaysSinceIrr;
            }
        }

        if (degreeDays > 0)
            myLai = computeLAI(degreeDays);
        else
            myLai = LAImin;

        if (type == TREE)
        {
            bool isLeafFall = false;

            if (latitude > 0)
                isLeafFall = (currentDoy >= doyStartSenescence);                        // north
            else
                isLeafFall = (currentDoy >= doyStartSenescence && currentDoy <= 182);   // south (182 = 30 June in leap years)

            if (isLeafFall)
            {
                if (currentDoy == doyStartSenescence || isEqual(LAIstartSenescence, NODATA))
                {
                    LAIstartSenescence = myLai;
                }
                else
                {
                    myLai = leafDevelopment::getLAISenescence(LAImin, LAIstartSenescence,
                                                            currentDoy - doyStartSenescence);
                }
            }

            myLai += LAIgrass;
        }
    }

    LAIpreviousDay = LAI;
    LAI = myLai;

    return true;
}


int Crit3DCrop::getDaysFromSowing(int doy) const
{
    if (sowingDoy == NODATA)
        return NODATA;

    int daysFromSowing = doy - sowingDoy;

    if (daysFromSowing < 0)
        daysFromSowing += 365;

    if (daysFromSowing > 365)
        daysFromSowing -= 365;

    return daysFromSowing;
}


bool Crit3DCrop::isInsideTypicalCycle(int doy) const
{
    int daysFromSowing = getDaysFromSowing(doy);

    if (daysFromSowing == NODATA)
        return false;

    return (daysFromSowing <= plantCycle);
}


bool Crit3DCrop::isPerennialCrop() const
{
    return (type == HERBACEOUS_PERENNIAL
             || type == GRASS
             || type == TREE
             || type == FALLOW
             || type ==  FALLOW_ANNUAL);
}



bool Crit3DCrop::isRootStatic() const
{
    return (type == HERBACEOUS_PERENNIAL ||
            type == GRASS ||
            type == FALLOW ||
            type == TREE);
}


/*!
 * \brief getSurfaceWaterPonding
 * \return maximum height of water pond [mm]
 * \todo taking into account tillage and crop development
 */
double Crit3DCrop::getSurfaceWaterPonding() const
{
    double clodHeight;          // [mm] height of clod

    if (isSowingCrop())
        clodHeight = 5.0;
    else
        clodHeight = 0.0;

    if (isEqual(maxSurfacePuddle, NODATA))
        return clodHeight;
    else
        return maxSurfacePuddle + clodHeight;
}


bool Crit3DCrop::needReset(const Crit3DDate& myDate, double latitude, double waterTableDepth)
{
    const int currentDoy = getDoyFromDate(myDate);

    if (isSowingCrop())
    {
        if (isLiving)
        {
            // living crop: check end of crop cycle
            const double ddDecrease = isEqual(degreeDaysDecrease, NODATA) ? 0.0 : degreeDaysDecrease;
            const double cycleTotalDD = degreeDaysEmergence + degreeDaysIncrease + ddDecrease;

            if ((degreeDays >= cycleTotalDD) || (getDaysFromSowing(currentDoy) > plantCycle))
            {
                isLiving = false;
                return true;
            }
        }
        else
        {
            // bare soil: check sowing
            const int sowingDoyPeriod = 30;
            const int daysFromSowing = getDaysFromSowing(currentDoy);

            // is sowing possible? (check period and watertable depth)
            if (daysFromSowing >= 0 && daysFromSowing <= sowingDoyPeriod)
            {
                const double waterTableThreshold = 0.2;

                if (isWaterSurplusResistant()
                        || isEqual(waterTableDepth, NODATA)
                        || waterTableDepth >= waterTableThreshold)
                {
                    isLiving = true;
                    return true;
                }
            }
        }
    }

    if (isPerennialCrop())
    {
        // perennial crop: reset at the end of crop season
        // January at north hemisphere, July at south
        if ((latitude > 0 && myDate.month == 1 && myDate.day == 1)
            || (latitude <= 0 && myDate.month == 7 && myDate.day == 1))
        {
            isLiving = true;
            return true;
        }
    }

    return false;
}


// reset of (already initialized) crop
// TODO: smart start (using meteo settings)
void Crit3DCrop::resetCrop(unsigned int nrLayers)
{
    // initialize roots
    if (! isBareSoil() && ! isRootStatic())
    {
        roots.rootDensity.assign(nrLayers, 0.0);
    }

    if (isSowingCrop())
        isEmerged = false;

    if (isLiving)
    {
        degreeDays = 0;

        if (!isBareSoil() && !isRootStatic())
        {
            roots.currentRootLength = 0.0;
            roots.rootDepth = roots.rootDepthMin;
        }

        LAI = LAImin;

        if (type == TREE)
            LAI += LAIgrass;

        LAIpreviousDay = LAI;
    }
    else
    {
        degreeDays = NODATA;
        LAI = NODATA;
        LAIpreviousDay = NODATA;

        // roots
        roots.currentRootLength = NODATA;
        roots.rootDepth = NODATA;
    }

    daysSinceIrrigation = NODATA;
    LAIstartSenescence = NODATA;
}


bool Crit3DCrop::dailyUpdate(const Crit3DDate &myDate, double latitude, const std::vector<soil::Crit1DLayer> &soilLayers,
                            double tmin, double tmax, double waterTableDepth, std::string &errorStr,
                            degreeDaysMethodType ddMethod)
{
    errorStr.clear();

    if (idCrop.empty())
        return false;

    const unsigned int nrLayers = unsigned(soilLayers.size());

    // check start/end crop cycle
    if (needReset(myDate, latitude, waterTableDepth))
    {
        resetCrop(nrLayers);
    }

    if (isLiving)
    {
        // update degree days
        const double dailyDD = getDailyDegreeIncrease(tmin, tmax, ddMethod);
        if (isEqual(dailyDD, NODATA))
        {
            errorStr = "Error in computing degree days for " + myDate.toISOString();
            return false;
        }

        degreeDays += dailyDD;

        // update LAI
        const int currentDoy = getDoyFromDate(myDate);
        if (! updateLAI(latitude, nrLayers, currentDoy))
        {
            errorStr = "Error in updating LAI for crop " + idCrop;
            return false;
        }

        // update roots
        updateRootDepth(degreeDays, waterTableDepth);
        root::computeRootDensity(this, soilLayers);
    }

    return true;
}


bool Crit3DCrop::restore(const Crit3DDate &myDate, double latitude, const std::vector<soil::Crit1DLayer> &soilLayers,
                         double currentWaterTable, std::string &myError)
{
    myError = "";
    if (idCrop == "") return false;

    unsigned int nrLayers = unsigned(soilLayers.size());

    // check start/end crop cycle (update isLiving)
    if (needReset(myDate, latitude, currentWaterTable))
    {
        resetCrop(nrLayers);
    }

    if (isLiving)
    {
        int currentDoy = getDoyFromDate(myDate);

        if ( !updateLAI(latitude, nrLayers, currentDoy))
        {
            myError = "Error in updating LAI for crop " + idCrop;
            return false;
        }

        // update roots
        updateRootDepth(degreeDays, currentWaterTable);
        root::computeRootDensity(this, soilLayers);
    }

    return true;
}


// update current root depth [m]
void Crit3DCrop::updateRootDepth(double currentDD, double waterTableDepth)
{
    if (! isLiving)
    {
        roots.currentRootLength = NODATA;
        roots.rootDepth = NODATA;
    }
    else
    {
        roots.currentRootLength = computeRootLength(currentDD, waterTableDepth);
        roots.rootDepth = roots.rootDepthMin + roots.currentRootLength;
    }
}


// return current root lenght [m]
double Crit3DCrop::computeRootLength(double currentDD, double waterTableDepth) const
{
    double newRootLength;

    if (isRootStatic())
    {
        newRootLength = roots.actualRootDepthMax - roots.rootDepthMin;
    }
    else
    {
        if (currentDD <= 0)
        {
            newRootLength = 0.0;
        }
        else
        {
            if (currentDD > roots.degreeDaysRootGrowth)
            {
                newRootLength = roots.actualRootDepthMax - roots.rootDepthMin;
            }
            else
            {
                // in order to avoid numerical divergences when calculating density through cardioid and gamma function
                currentDD = std::max(currentDD, 1.0);
                newRootLength = root::getRootLengthDD(roots, currentDD, degreeDaysEmergence);
            }
        }
    }

    if (isEqual(waterTableDepth, NODATA))
    {
        return newRootLength;
    }

    // WATERTABLE
    // Nel saturo le radici vanno in asfissia
    // per cui si mantengono a distanza dalla falda nella fase di crescita
    // le radici possono crescere (max 2 cm al giorno) se la falda è più bassa o si sta abbassando
    // restano invariate se:
    // 1) sono water resistant (riso)
    // 2) sono statiche (alberi ed erbacee perenni)
    // 3) non sono più in fase di crescita
    // 4) sono già dentro la falda (currentRootDepth > waterTableDepth)
    const double MAX_DAILY_GROWTH = 0.02;             // [m]
    const double MIN_WATERTABLE_DISTANCE = 0.1;       // [m]

    if (! isWaterSurplusResistant()
        && ! isRootStatic()
        && ! isEqual(roots.currentRootLength, NODATA)
        && newRootLength > roots.currentRootLength)
    {
        // la fase di crescita è finita
        if (currentDD > roots.degreeDaysRootGrowth)
            newRootLength = roots.currentRootLength;
        else
            newRootLength = std::min(newRootLength, roots.currentRootLength + MAX_DAILY_GROWTH);

        // maximum root lenght
        double maxRootLenght = waterTableDepth - MIN_WATERTABLE_DISTANCE - roots.rootDepthMin;
        if (newRootLength > maxRootLenght)
        {
            newRootLength = std::max(roots.currentRootLength, maxRootLenght);
        }
    }

    return newRootLength;
}


/*! \brief computeRootLength3D
 *  compute current root lenght and root depth
 *  function for Criteria3D (update key variables)
 *  \param currentDegreeDays    [°C]
 *  \param totalSoilDepth       [m]
 */
void Crit3DCrop::computeRootLength3D(double currentDegreeDays, double totalSoilDepth)
{
    // set actualRootDepthMax
    if ( isEqual(totalSoilDepth, NODATA) )
    {
        roots.actualRootDepthMax = roots.rootDepthMax;
    }
    else
    {
        roots.actualRootDepthMax = std::min(roots.rootDepthMax, totalSoilDepth);
    }

    // set currentRootLength
    if (isRootStatic())
    {
        roots.currentRootLength = roots.actualRootDepthMax - roots.rootDepthMin;
    }
    else
    {
        if (currentDegreeDays <= 0)
        {
            roots.currentRootLength = 0.0;
        }
        else
        {
            if (currentDegreeDays > roots.degreeDaysRootGrowth)
            {
                roots.currentRootLength = roots.actualRootDepthMax - roots.rootDepthMin;
            }
            else
            {
                // in order to avoid numerical divergences
                currentDegreeDays = std::max(currentDegreeDays, 1.0);
                roots.currentRootLength = root::getRootLengthDD(roots, currentDegreeDays, degreeDaysEmergence);
            }
        }
    }

    // set rootDepth
    roots.rootDepth = roots.rootDepthMin + roots.currentRootLength;
}


/*! \brief getCoveredSurfaceFraction
 *  \return covered surface fraction [-]
 *  \ref Liangxia Zhang, Zhongmin Hu, Jiangwen Fan, Decheng Zhou & Fengpei Tang, 2014
 *  A meta-analysis of the canopy light extinction coefficient in terrestrial ecosystems
 *  "Cropland had the highest value of K (0.62), followed by broadleaf forest (0.59)
 *  shrubland (0.56), grassland (0.50), and needleleaf forest (0.45)"
 */
double Crit3DCrop::getCoveredSurfaceFraction() const
{
    if (idCrop.empty() || !isLiving || LAI < EPSILON)
        return 0;

    // [-] light extinction coefficient
    double k = 0.6;

    // Zhang et al., 2014
    switch (type) {
    case HERBACEOUS_ANNUAL:
    case HERBACEOUS_PERENNIAL:
    case HORTICULTURAL:
        k = 0.62;   // cropland
        break;
    case GRASS:
        k = 0.50;   // grassland
        break;
    case TREE:
        k = 0.59;   // broadleaf (needleleaf will be 0.45)
        break;
    default:
        k = 0.60;
        break;
    }

    return 1.0 - exp(-k * LAI);
}


double Crit3DCrop::getMaxEvaporation(double ET0) const
{
    const double bareFraction = 1.0 - getCoveredSurfaceFraction();

    return ET0 * bareFraction;
}


double Crit3DCrop::getMaxTranspiration(double ET0) const
{
    if (idCrop.empty() || !isLiving || LAI < EPSILON)
        return 0;

    const double coverFraction = getCoveredSurfaceFraction();
    const double kcFactor = 1.0 + (kcMax - 1.0) * coverFraction;

    return ET0 * coverFraction * kcFactor;
}


/*!
 * \brief getCropWaterDeficit
 * \return sum of water deficit (mm) in the rooting zone
 */
double Crit3DCrop::getCropWaterDeficit(const std::vector<soil::Crit1DLayer> &soilLayers)
{
    //check
    if (! isLiving) return NODATA;
    if (roots.rootDepth <= roots.rootDepthMin) return NODATA;
    if (roots.firstRootLayer == NODATA) return NODATA;

    double waterDeficitSum = 0.0;
    for (int i = roots.firstRootLayer; i <= roots.lastRootLayer; i++)
    {
        waterDeficitSum += soilLayers[unsigned(i)].FC - soilLayers[unsigned(i)].waterContent;
    }

    return std::max(waterDeficitSum, 0.);
}


/*!
 * \brief computeTranspiration
 * \return total transpiration and layerTranspiration vector [mm]
 * \return transpStressOnly [mm] transpiration with only scarcity stress
 * \return transpExcessOnly [mm] transpiration with only surplus stress
 */
double Crit3DCrop::computeTranspiration(const double maxTranspiration, const std::vector<soil::Crit1DLayer> &soilLayers,
                                        double& transpStressOnly, double& transpExcessOnly)
{
    // initialize
    transpStressOnly = 0.0;                         // [mm] actual transpiration with only water scarsity stress
    transpExcessOnly = 0.0;                         // [mm] actual transpiration with only water surplus stress

    // checks
    if (idCrop.empty() || ! isLiving)
        return 0.0;

    if (roots.rootDepth <= roots.rootDepthMin)
        return 0.0;

    if (roots.firstRootLayer == NODATA)
        return 0.0;

    if (maxTranspiration < EPSILON)
        return 0.0;

    double totRootDensityWithoutStress = 0.0;       // [-]
    double redistribution = 0.0;                    // [mm]

    double thetaWP;                                 // [m3 m-3] volumetric water content at Wilting Point
    double cropWP;                                  // [mm] wilting point specific for crop
    double waterSurplusThreshold;                   // [mm] water surplus stress threshold
    double waterScarcityThreshold;                  // [mm] water scarcity stress threshold

    // water surplus stress [-]
    const double WSS = isWaterSurplusResistant() ? 0.0 : 0.5;

    const unsigned nrLayers = static_cast<unsigned>(soilLayers.size());

    // initialize vectors
    layerTranspiration.assign(nrLayers, 0.0);
    isLayerStressed.assign(nrLayers, false);

    for (int i = roots.firstRootLayer; i <= roots.lastRootLayer; ++i)
    {
        if (soilLayers[i].horizonPtr == nullptr)
        {
            // no transpiration and excluded from redistribution
            isLayerStressed[i] = true;
            continue;
        }

        const auto& horizon = *(soilLayers[i].horizonPtr);

        // [mm]
        waterSurplusThreshold = soilLayers[i].SAT - (WSS * (soilLayers[i].SAT - soilLayers[i].FC));
        // [-]
        thetaWP = soil::thetaFromSignPsi(-soil::cmTokPa(psiLeaf), horizon);
        // [mm]
        cropWP = thetaWP * soilLayers[i].thickness * soilLayers[i].soilFraction * 1000.;

        // [mm]
        waterScarcityThreshold = soilLayers[i].FC - fRAW * (soilLayers[i].FC - cropWP);

        // =====================
        // WATER SURPLUS
        // =====================
        if ((soilLayers[i].waterContent - waterSurplusThreshold) > EPSILON)
        {
            // denominator is zero for water surplus resistant crops (WSS = 0)
            const double surplusRange = soilLayers[i].SAT - waterSurplusThreshold;
            double ratio = 0.0;
            if (surplusRange > EPSILON)
                ratio = std::clamp((soilLayers[i].SAT - soilLayers[i].waterContent) / surplusRange, 0.0, 1.0);
            else if (isWaterSurplusResistant())
                ratio = 1.0;

            layerTranspiration[i] = maxTranspiration * roots.rootDensity[i] * ratio;

            transpExcessOnly += layerTranspiration[i];
            transpStressOnly += maxTranspiration * roots.rootDensity[i];
            isLayerStressed[i] = true;
        }

        // =====================
        // WATER SCARCITY
        // =====================
        else if (soilLayers[i].waterContent < waterScarcityThreshold)
        {
            if (soilLayers[i].waterContent <= cropWP || (waterScarcityThreshold - cropWP) < EPSILON)
            {
                // wilting point
                layerTranspiration[i] = 0;
            }
            else
            {
                layerTranspiration[i] = maxTranspiration * roots.rootDensity[i] *
                                        ((soilLayers[i].waterContent - cropWP) / (waterScarcityThreshold - cropWP));
            }

            transpStressOnly += layerTranspiration[i];
            transpExcessOnly += maxTranspiration * roots.rootDensity[i];
            isLayerStressed[i] = true;
        }

        // =====================
        // NORMAL CONDITIONS
        // =====================
        else
        {
            layerTranspiration[i] = maxTranspiration * roots.rootDensity[i];

            transpStressOnly += layerTranspiration[i];
            transpExcessOnly += layerTranspiration[i];

            if ((soilLayers[i].waterContent - layerTranspiration[i]) > waterScarcityThreshold)
            {
                isLayerStressed[i] = false;
                totRootDensityWithoutStress +=  roots.rootDensity[i];
            }
            else
            {
                isLayerStressed[i] = true;
            }
        }
    }

    // WATER STRESS [-]
    const double firstWaterStress = 1 - (transpStressOnly / maxTranspiration);

    // root water uptake compensation
    if (firstWaterStress > EPSILON && totRootDensityWithoutStress > EPSILON)
    {
        // redistribution acts on not stressed roots
        redistribution = std::min(firstWaterStress, totRootDensityWithoutStress) * maxTranspiration;

        for (int i = roots.firstRootLayer; i <= roots.lastRootLayer; ++i)
        {
            if (! isLayerStressed[i])
            {
                const double addLayerTransp = redistribution * (roots.rootDensity[i] / totRootDensityWithoutStress);
                layerTranspiration[i] += addLayerTransp;
                transpStressOnly += addLayerTransp;
            }
        }
    }

    double actualTranspiration = 0;
    for (int i = roots.firstRootLayer; i <= roots.lastRootLayer; ++i)
    {
        actualTranspiration += layerTranspiration[static_cast<unsigned>(i)];
    }

    return actualTranspiration;
}


speciesType getCropType(std::string cropType, bool &isOk)
{
    isOk = true;

    // lower case
    std::transform(cropType.begin(), cropType.end(), cropType.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (cropType == "herbaceous")
        return HERBACEOUS_ANNUAL;
    else if (cropType == "herbaceous_perennial")
        return HERBACEOUS_PERENNIAL;
    else if (cropType == "horticultural")
        return HORTICULTURAL;
    else if (cropType == "grass")
        return GRASS;
    else if (cropType == "fallow")
        return FALLOW;
    else if (cropType == "annual_fallow" || cropType == "fallow_annual")
        return FALLOW_ANNUAL;
    else if (cropType == "tree" || cropType == "fruit_tree")
        return TREE;
    else if (cropType == "bare" || cropType == "bare_soil")
        return BARESOIL;

    // type not valid
    isOk = false;
    return BARESOIL;
}


std::string getCropTypeString(speciesType cropType)
{
    switch (cropType)
    {
    case HERBACEOUS_ANNUAL:
        return "herbaceous";
    case HERBACEOUS_PERENNIAL:
        return "herbaceous_perennial";
    case HORTICULTURAL:
        return "horticultural";
    case GRASS:
        return "grass";
    case FALLOW:
        return "fallow";
    case FALLOW_ANNUAL:
        return "fallow_annual";
    case TREE:
        return "tree";
    case BARESOIL:
        return "bare_soil";
    }

    return "No crop type";
}


/*!
 * \brief checkParameters
 * check consistency of crop parameters (after loading from db)
 * \return false if a parameter is missing or out of range, errorStr describes all problems
 */
bool Crit3DCrop::checkParameters(std::string &errorStr) const
{
    errorStr.clear();

    if (isBareSoil())
        return true;

    auto addError = [&errorStr](const std::string &msg)
    {
        if (! errorStr.empty())
            errorStr += "; ";
        errorStr += msg;
    };

    auto isMissing = [](double value) { return isEqual(value, NODATA); };

    // LAI
    if (isMissing(LAImin) || isMissing(LAImax))
        addError("missing lai_min or lai_max");
    else if (LAImin < 0 || LAImax < LAImin)
        addError("lai_min and lai_max must satisfy 0 <= lai_min <= lai_max");

    if (isMissing(LAIcurve_a) || isMissing(LAIcurve_b))
        addError("missing lai_curve_factor_a or lai_curve_factor_b");

    // thermal parameters
    if (isMissing(thermalThreshold))
        addError("missing thermal_threshold");
    else if (! isMissing(upperThermalThreshold) && upperThermalThreshold <= thermalThreshold)
        addError("upper_thermal_threshold must be greater than thermal_threshold");

    if (isMissing(degreeDaysIncrease) || degreeDaysIncrease <= 0)
        addError("degree_days_lai_increase must be > 0");

    // degree_days_lai_decrease may be missing
    if (! isMissing(degreeDaysDecrease) && degreeDaysDecrease < 0)
        addError("degree_days_lai_decrease must be >= 0");

    // sowing crops
    if (isSowingCrop())
    {
        if (sowingDoy == NODATA || (sowingDoy < -180) || sowingDoy > 366)
            addError("sowing_doy must be in [-180, 366]");

        if (plantCycle == NODATA || plantCycle <= 0)
            addError("plant_cycle_max_duration must be > 0");
    }

    // roots
    if (isMissing(roots.rootDepthMin) || isMissing(roots.rootDepthMax))
        addError("missing root_depth_zero or root_depth_max");
    else if (roots.rootDepthMin < 0 || roots.rootDepthMax <= roots.rootDepthMin)
        addError("root depths must satisfy 0 <= root_depth_zero < root_depth_max");

    // water needs
    if (isMissing(kcMax) || kcMax <= 0)
        addError("kc_max must be > 0");

    if (fRAW < 0 || (fRAW > 1))
        addError("raw_fraction must be in [0, 1]");

    if (psiLeaf <= 0)
        addError("psi_leaf must be > 0");

    return errorStr.empty();
}

