/*!
    soil.cpp

    \copyright 2016 Fausto Tomei, Gabriele Antolini,
    Alberto Pistocchi, Marco Bittelli, Antonio Volta, Laura Costantini

    You should have received a copy of the GNU General Public License
    along with Nome-Programma.  If not, see <http://www.gnu.org/licenses/>.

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
    fausto.tomei@gmail.com
    ftomei@arpae.it
*/

#include <cmath>
#include <algorithm>

#include "soil.h"
#include "commonConstants.h"
#include "basicMath.h"
#include "furtherMathFunctions.h"


namespace soil
{
    Crit3DHorizonDbData::Crit3DHorizonDbData()
    {
        horizonNr = NODATA;
        upperDepth = NODATA;
        lowerDepth = NODATA;
        sand = NODATA;
        silt = NODATA;
        clay = NODATA;
        coarseFragments = NODATA;
        organicMatter = NODATA;
        bulkDensity = NODATA;
        thetaSat = NODATA;
        kSat = NODATA;
        effectiveCohesion = NODATA;
        frictionAngle = NODATA;
    }

    Crit3DFittingOptions::Crit3DFittingOptions()
    {
        // default
        waterRetentionCurve = MODIFIEDVANGENUCHTEN;
        useWaterRetentionData = true;
        airEntryFixed = true;
        mRestriction = true;
    }

    Crit1DLayer::Crit1DLayer()
    {
        depth = NODATA;
        thickness = NODATA;
        soilFraction = NODATA;

        waterContent = NODATA;
        waterPotential = NODATA;

        SAT = NODATA;
        FC = NODATA;
        WP = NODATA;
        HH = NODATA;

        critical = NODATA;
        maxInfiltration = NODATA;
        flux = NODATA;
        factorOfSafety = NODATA;

        horizonPtr = nullptr;
    }

    Crit3DTexture::Crit3DTexture()
    {
        sand = NODATA;
        silt = NODATA;
        clay = NODATA;
        classUSDA = NODATA;
        classNL = NODATA;
        classUSCS = NODATA;
        classNameUSDA = "UNDEFINED";
    }

    Crit3DTexture::Crit3DTexture (double mySand, double mySilt, double myClay)
    {
        sand = mySand;
        silt = mySilt;
        clay = myClay;
        classUSDA = getUSDATextureClass(sand, silt, clay);
        classNL = getNLTextureClass(sand, silt, clay);

        classUSCS = NODATA;
        classNameUSDA = "UNDEFINED";
    }

    Crit3DVanGenuchten::Crit3DVanGenuchten()
    {
        alpha = NODATA;
        n = NODATA;
        m = NODATA;
        he = NODATA;
        sc = NODATA;
        thetaR = NODATA;
        thetaS = NODATA;
        refThetaS = NODATA;
    }

    Crit3DGeotechnicsClass::Crit3DGeotechnicsClass()
    {
        effectiveCohesion = NODATA;
        frictionAngle = NODATA;
    }

    Crit3DDriessen::Crit3DDriessen()
    {
        k0 = NODATA;
        gravConductivity = NODATA;
        maxSorptivity = NODATA;
    }

    Crit3DWaterConductivity::Crit3DWaterConductivity()
    {
        kSat = NODATA;
        l = NODATA;
        denominator_free = NODATA;
        denominator_closed = NODATA;
    }


    Crit3DHorizon::Crit3DHorizon()
    {
        upperDepth = NODATA;
        lowerDepth = NODATA;

        coarseFragments = NODATA;
        organicMatter = NODATA;
        bulkDensity = NODATA;
        effectiveCohesion = NODATA;
        frictionAngle = NODATA;

        fieldCapacity = NODATA;
        wiltingPoint = NODATA;
        hygroscopicHumidity = NODATA;

        waterContentSAT = NODATA;
        waterContentFC = NODATA;
        waterContentWP = NODATA;
        waterContentHH = NODATA;
        waterContentThetaR = NODATA;

        PH = NODATA;
        CEC = NODATA;
    }


    void Crit3DSoil::initialize(const std::string &soilCode, int nrHorizons)
    {
        cleanSoil();

        code = soilCode;

        if (nrHorizons > 0)
        {
            horizon.resize(nrHorizons);
            totalDepth = 0;
        }
    }

    bool Crit3DSoil::addHorizon(int indexHorizon, const Crit3DHorizon &newHorizon)
    {
        if ( indexHorizon < 0 ||
             indexHorizon > static_cast<int>(horizon.size()) )
            return false;

        horizon.insert(horizon.begin() + indexHorizon, newHorizon);
        return true;
    }

    bool Crit3DSoil::deleteHorizon(int indexHorizon)
    {
        if (indexHorizon < 0 ||
            indexHorizon >= static_cast<int>(horizon.size()))
            return false;

        horizon.erase(horizon.begin() + indexHorizon);
        return true;
    }

    // depth [m]
    int Crit3DSoil::getHorizonIndex(double depth) const
    {
        for (int i = 0; i < nrHorizons(); ++i)
        {
            const bool isLast = (i == lastHorizon());

            if (depth >= horizon[i].upperDepth &&
                (depth < horizon[i].lowerDepth ||
                 (isLast && depth <= horizon[i].lowerDepth + EPSILON)))
            {
                return static_cast<int>(i);
            }
        }

       return NODATA;
    }


    void Crit3DSoil::cleanSoil()
    {
        for (unsigned int i = 0; i < horizon.size(); i++)
        {
            horizon[i].dbData.waterRetention.clear();
        }

        horizon.clear();
        totalDepth = 0;

        id = NODATA;
        code = "";
        name = "";
    }


    bool Crit1DLayer::setLayer(Crit3DHorizon *horizonPointer)
    {
        if (horizonPointer == nullptr)
            return false;

        horizonPtr = horizonPointer;

        // [-]
        soilFraction = horizonPtr->getSoilFraction();

        // [mm]
        SAT = horizonPtr->waterContentSAT * thickness * 1000.;
        FC = horizonPtr->waterContentFC * thickness * 1000.;
        WP = horizonPtr->waterContentWP * thickness * 1000.;
        HH = horizonPtr->waterContentHH * thickness * 1000.;
        critical = FC;

        return true;
    }


    int getUSDATextureClass(const Crit3DTexture &texture)
    {
        return getUSDATextureClass(texture.sand, texture.silt, texture.clay);
    }


    /*!
     * \brief getUSDATextureClass
     * returns the USDA soil texture class from sand, silt and clay content.
     * Input is accepted if the sum is 100 +/- 2% and is normalized to 100%.
     * \param sand, silt, clay [%]
     * \return USDA class index [1-12], NODATA if input is missing or invalid
     */
    int getUSDATextureClass(double sand, double silt, double clay)
    {
        if (isEqual(sand, NODATA) || isEqual(silt, NODATA) || isEqual(clay, NODATA))
            return NODATA;

        if (sand < 0 || silt < 0 || clay < 0)
            return NODATA;

        const double total = sand + silt + clay;
        if (std::fabs(total - 100.) > 2.0)
            return NODATA;

        // normalize
        const double normalizeFactor = 100. / total;
        sand  *= normalizeFactor;
        clay  *= normalizeFactor;
        silt = std::max(0.0, 100.0 - sand - clay);

        int myClass = NODATA;

        /*! clay */
        if (clay >= 40)
            myClass = 12;

        /*! silty clay */
        if ((silt >= 40) && (clay >= 40))
            myClass = 11;

        /*! sandy clay */
        if ((clay >= 35) && (sand >= 45))
            myClass = 10;

        /*! silty loam */
        if (((clay < 27.5) && (silt >= 50) && (silt <= 80))
                || ((clay >= 12.5) && (silt >= 80)))
            myClass = 4;

        /*! silt */
        if ((clay < 12.5) && (silt >= 80))
            myClass = 6;

        /*! silty clay loam */
        if ((clay < 40) && (sand < 20) && (clay >= 27.5))
            myClass = 8;

        /*! sandy loam  */
        if (((clay < 20) && (sand >= 52.5)) ||
           ((clay < 7.5) && (silt < 50) && (sand <= 52.5)))
            myClass = 3;

        /*! loamy sand */
        if ((sand >= 70) && (clay <= (sand - 70)))
            myClass = 2;

        /*! sand */
        if ((sand >= 85) && (clay <= (2 * sand -170)))
            myClass = 1;

        /*! sandy clay loam */
        if ((clay >= 20) && (clay < 35) && (sand >= 45) && (silt <= 27.5))
            myClass = 7;

        /*! loam */
        if ((clay >= 7.5) && (clay < 27.5) && (sand < 52.5)
                && (silt >= 27.5) && (silt < 50))
            myClass = 5;

        /*! clay loam */
        if ((clay >= 27.5) && (clay < 40) && (sand >= 20) && (sand < 45))
            myClass = 9;

        return myClass;
    }


    int getNLTextureClass(const Crit3DTexture &texture)
    {
        return getNLTextureClass(texture.sand, texture.silt, texture.clay);
    }

    /*!
     * \brief NL texture (used by Driessen) different from USDA only in clay zone
     * \param sand, silt, clay [%]
     */
    int getNLTextureClass(double sand, double silt, double clay)
    {
        if (isEqual(sand, NODATA) || isEqual(silt, NODATA) || isEqual(clay, NODATA))
            return NODATA;

        if (sand < 0 || silt < 0 || clay < 0)
            return NODATA;

        const double total = sand + silt + clay;
        if (std::fabs(total - 100.) > 2.0)
            return NODATA;

        // normalize
        const double normalizeFactor = 100. / total;
        sand  *= normalizeFactor;
        clay  *= normalizeFactor;
        silt = std::max(0.0, 100.0 - sand - clay);

        /*! heavy clay */
        if (clay >= 60) return 12;

        if (clay >= 40)
        {
            /*! silty clay */
            if (silt >= 40)
                return 11;

            /*! light clay */
            return 10;
        }

        return getUSDATextureClass(sand, silt, clay);
    }


    /*!
     * \brief getUSCSClass
     * estimates the USCS class of a horizon from USDA texture, coarse fragments and organic matter.
     * Conservative approximation for regional-scale slope stability modelling:
     * - USCS fines and gravel derived from USDA fractions (k = 0.15; gravel = 2/3 of coarse fragments)
     * - plasticity from clay/(silt+clay) in coarse soils, from clay content in fine soils
     * - organic soils (ISO 14688-2): OM > 6% (fine soils), > 20% or > 6% with fines >= 25% (coarse soils)
     * - no gradation/Atterberg data: GW, SW, MH never assigned
     * \param horizon: texture [%], coarseFragments [-] 0-1, organicMatter [-] 0-1
     * \return USCS class index [1-18], NODATA if input is invalid
     */
    int getUSCSClass(const Crit3DHorizon &horizon)
    {
        const double sand = horizon.texture.sand;
        const double silt = horizon.texture.silt;
        const double clay = horizon.texture.clay;

        const int classUSDA = getUSDATextureClass(sand, silt, clay);
        if (classUSDA == NODATA)
            return NODATA;

        if (horizon.coarseFragments < 0 || (horizon.coarseFragments > 1))
            return NODATA;

        // fractions of fine earth (normalized)
        const double total = sand + silt + clay;
        const double clayPerc = clay * 100. / total;
        const double sandPerc = sand * 100. / total;
        const double soilFraction = horizon.getSoilFraction();

        const double finesUSDA = (silt + clay) * 100. / total;

        // clay fraction of USDA fines (< 0.05 mm) [-], plasticity proxy of fines
        const double clayInFines = (finesUSDA > 0.) ? (clayPerc / finesUSDA) : 0.;
        // indicative thresholds: < 0.20 silty fines, 0.20-0.30 borderline, >= 0.30 clayey fines
        const bool isClayeyFines = (clayInFines >= 0.30);
        const bool isSiltyClayey = (clayInFines >= 0.20) && !isClayeyFines;

        // USCS fines (< 0.075 mm) from USDA fines (< 0.05 mm) [%]
        // empirical, fitted on a log-normal PSD over the USDA triangle
        const double k = 0.15;
        const double finesUSCS = finesUSDA + k * sandPerc * finesUSDA / 100.;

        // [-] fractions of the whole soil
        const double finesUSCSFraction = finesUSCS / 100.;
        const double fineFraction   = finesUSCSFraction * soilFraction;
        const double coarseFraction = horizon.coarseFragments + (1. - finesUSCSFraction) * soilFraction;

        // organic matter levels (ISO 14688-2): medium 6-20%, high > 20%
        const bool isMediumOrganic = (horizon.organicMatter > 0.06);
        const bool isHighOrganic   = (horizon.organicMatter > 0.20);

        // COARSE grained soils
        if (coarseFraction > 0.5)
        {
            // high OM, or medium OM with abundant fine matrix (>= 25%): organic matrix controls behaviour
            if (isHighOrganic || (isMediumOrganic && fineFraction >= 0.25))
                return 16;                          // OL (cautelativo)

            // assumption: 2/3 of USDA coarse fragments (> 2 mm) are USCS gravel (> 4.75 mm)
            // equal to D_max ~25 mm
            const double gravelFraction = 0.66 * horizon.coarseFragments;

            if (gravelFraction / coarseFraction > 0.5)
            {
                // GRAVELS
                if (fineFraction < 0.05)
                    return 2;                           // GP (also GW), conservative
                if (fineFraction < 0.12)
                    return 5;                           // GP-GM (also GP-GC)
                if (isClayeyFines)
                    return 4;                           // GC
                if (isSiltyClayey)
                    return 6;                           // GC-GM
                return 3;                               // GM
            }
            else
            {
                // SANDS
                if (fineFraction < 0.12)
                    return 8;                           // SP (also SW, SP-SM, SP-SC)
                if (isClayeyFines)
                    return 10;                          // SC
                if (isSiltyClayey)
                    return 11;                          // SC-SM
                return 9;                               // SM
            }
        }

        // FINE grained soils
        switch (classUSDA)
        {
        case 12:    // clay
        case 11:    // silty clay
            return isMediumOrganic ? 17 : 15;       // OH : CH

        case 9:     // clay loam
        case 8:     // silty clay loam
            // no plasticity data: high clay content may have LL > 50 -> CH (conservative)
            if (clayPerc >= 35.)
                return isMediumOrganic ? 17 : 15;   // OH : CH
            return isMediumOrganic ? 16 : 14;       // OL : CL

        case 10:    // sandy clay (LL usually < 50)
        case 7:     // sandy clay loam
            return isMediumOrganic ? 16 : 14;       // OL : CL

        case 5:     // loam
            return isMediumOrganic ? 16 : 12;       // OL : CL-ML

        case 4:     // silt loam
        case 6:     // silt
            if (isMediumOrganic)
                return 16;                          // OL
            return (clayPerc >= 20.) ? 12 : 13;     // CL-ML : ML

        default:    // sand, loamy sand, sandy loam
            return isMediumOrganic ? 16 : 13;       // OL : ML
        }
    }


    /*!
     * \brief estimate soil particle density [g cm-3] from organic matter fraction
     * (Rühlmann et al., 2006)
     * \param organicMatter: gravimetric organic matter fraction [kg kg-1], 0..1
     */
    double estimateParticleDensity(double organicMatter)
    {
        if (isEqual(organicMatter, NODATA))
            organicMatter = MINIMUM_ORGANIC_MATTER;

        organicMatter = std::clamp(organicMatter, 0.0, 1.0);

        /*! Driessen (1986) old version */
        // return 1.0 / ((1.0 - organicMatter) / QUARTZ_DENSITY + organicMatter / 1.43);

        /*! Rühlmann et al. (2006) */
        constexpr double MINERAL_DENSITY = 2.684;
        constexpr double OM_DENSITY_INTERCEPT = 1.127;
        constexpr double OM_DENSITY_SLOPE = 0.373;

        // organic matter particle density, increasing with organic matter content [g cm-3]
        const double organicDensity = OM_DENSITY_INTERCEPT + OM_DENSITY_SLOPE * organicMatter;

        // harmonic mixing of mineral and organic phases
        return 1.0 / ((1.0 - organicMatter) / MINERAL_DENSITY
                      + organicMatter / organicDensity);
    }


    /*!
     * \brief estimate total porosity [m3 m-3] from textural class refThetaS,
     * corrected for organic matter above the reference value (Hamamoto et al., 2012)
     * \return total porosity, or NODATA if refThetaS is missing
     */
    double estimateRefTotalPorosity(const Crit3DHorizon &horizon)
    {
        const double refThetaS = horizon.vanGenuchten.refThetaS;
        if (isEqual(refThetaS, NODATA))
            return NODATA;

        // gravimetric organic matter fraction [kg kg-1]
        double organicMatter = horizon.organicMatter;
        if (isEqual(organicMatter, NODATA))
            organicMatter = MINIMUM_ORGANIC_MATTER;

        organicMatter = std::clamp(organicMatter, 0.0, 1.0);

        // organic matter content implicitly represented by refThetaS
        constexpr double REFERENCE_OM = 0.01;

        // NOTE: Do not replace with estimateParticleDensity() (Rühlmann et al., 2006).
        // 1.0 and 2.7 g cm-3 are nominal values required to match the empirical OMF
        // calibration (Hamamoto et al., 2012), whereas Rühlmann's particle density
        // is used for physical mass-volume conversions (bulk density <-> porosity).
        constexpr double OM_DENSITY = 1.0;      // organic matter particle density [g cm-3]
        constexpr double MINERAL_DENSITY = 2.7;   // mineral particle density [g cm-3]

        // porosity increase as a function of the gravimetric organic matter fraction w
        auto porosityIncrease = [&](double w)
        {
            // volumetric organic matter fraction of the solid phase [m3 m-3]
            const double vOM  = w / OM_DENSITY;
            const double vMin = (1.0 - w) / MINERAL_DENSITY;
            const double OMF  = vOM / (vOM + vMin);

            // nonlinear increase with OMF
            return 0.5 * OMF / (1.3 + OMF);   // TODO: verify against Hamamoto et al. (2012)
        };

        // porosity change due to organic matter above the reference value
        const double delta = porosityIncrease(organicMatter) - porosityIncrease(REFERENCE_OM);

        const double refPorosity = refThetaS / (1.0 - TRAPPED_AIR_FRACTION);
        const double minPorosity = std::min(refPorosity, MAX_POROSITY);
        return std::clamp(refPorosity + delta, minPorosity, MAX_POROSITY);
    }


    /*!
     * \brief estimate bulk density [g cm-3] from total porosity [m3 m-3] and particle density
     * if totalPorosity is NODATA, it is estimated from the horizon and corrected for depth
     * \return bulk density, or NODATA if porosity cannot be estimated
     */
    double estimateBulkDensity(const Crit3DHorizon &horizon, double totalPorosity)
    {
        constexpr double REFERENCE_DEPTH = 0.3;    // depth where compaction starts [m]
        constexpr double MAX_DEPTH       = 2.0;    // depth where correction stops increasing [m]
        constexpr double DEPTH_COEFF     = 0.04;   // empirical compaction coefficient [m-1]

        if (isEqual(totalPorosity, NODATA))
        {
            totalPorosity = estimateRefTotalPorosity(horizon);
            if (isEqual(totalPorosity, NODATA))
                return NODATA;

            // empirical depth correction: increasing compaction below REFERENCE_DEPTH
            // applied to porosity, so that porosity and bulk density stay consistent
            const double depth = (horizon.upperDepth + horizon.lowerDepth) * 0.5;              // [m]
            const double effectiveDepth = std::clamp(depth, REFERENCE_DEPTH, MAX_DEPTH);
            const double correctionFactor = 1.0 + DEPTH_COEFF * (effectiveDepth - REFERENCE_DEPTH);

            // equivalent to multiplying bulk density by correctionFactor
            totalPorosity = 1.0 - (1.0 - totalPorosity) * correctionFactor;
        }

        totalPorosity = std::clamp(totalPorosity, MIN_POROSITY, MAX_POROSITY);

        const double particleDensity = estimateParticleDensity(horizon.organicMatter);   // [g cm-3]
        if (particleDensity <= 0.0)
            return NODATA;

        return (1.0 - totalPorosity) * particleDensity;
    }


    /*!
     * \brief estimate total porosity [m3 m-3] from bulk density [g cm-3] and particle density
     * \return total porosity, or NODATA if bulk density is missing or invalid
     */
    double estimateTotalPorosity(const Crit3DHorizon &horizon, double bulkDensity)
    {
        if (isEqual(bulkDensity, NODATA) || bulkDensity <= 0.0)
            return NODATA;

        const double particleDensity = estimateParticleDensity(horizon.organicMatter);

        if (particleDensity <= 0.0)
            return NODATA;

        const double totalPorosity = 1.0 - (bulkDensity / particleDensity);

        return std::clamp(totalPorosity, MIN_POROSITY, MAX_POROSITY);
    }


    /*!
     * \brief return parameter delta [-] of Assouline (2006) bulk density - hydraulic conductivity model
     * \param textureClass: USDA texture class (1 = sand ... 12 = clay)
     * \return delta, or NODATA if textureClass is out of range
     */
    double getAssoulineDelta(int textureClass)
    {
        // delta per USDA class, interpolated from ranges in Assouline (2006):
        // sand 4-6 (calibrated sand: 5), loamy soils 2-4; clay classes extrapolated
        static constexpr double DELTA[12] =
            {
                5.0,    //  1 sand
                4.5,    //  2 loamy sand
                3.5,    //  3 sandy loam
                3.5,    //  4 silt loam
                3.0,    //  5 loam
                3.5,    //  6 silt
                3.5,    //  7 sandy clay loam
                3.0,    //  8 silty clay loam
                3.0,    //  9 clay loam
                3.5,    // 10 sandy clay
                3.0,    // 11 silty clay
                3.0     // 12 clay
            };

        if ((textureClass < 1) || textureClass > 12)
            return NODATA;

        return DELTA[textureClass - 1];
    }


    /*!
    * \brief estimate saturated hydraulic conductivity [cm day-1] from saturated water content [m3 m-3],
    * scaling the reference kSat with Assouline (2006), assuming constant particle density
    * \return kSat, or NODATA if inputs are missing or invalid
    */
    double estimateSaturatedConductivity(const Crit3DHorizon &horizon, double totalPorosity)
    {
        constexpr double MIN_KSAT_RATIO = 0.01;             // cap on empirical decrease [-]
        constexpr double MAX_KSAT_RATIO = 50.0;             // cap on empirical increase [-]

        if (isEqual(totalPorosity, NODATA) || totalPorosity <= 0.0)
            return NODATA;

        const double refKSat = horizon.waterConductivity.kSat;               // [cm day-1]
        if (isEqual(refKSat, NODATA) || refKSat <= 0.0)
            return NODATA;

        // reference porosity: must correspond to the state at which refKSat is defined
        double refTotalPorosity = horizon.vanGenuchten.refThetaS;            // [m3 m-3]
        if (isEqual(refTotalPorosity, NODATA) || refTotalPorosity <= 0.0)
            return NODATA;

        const double delta = getAssoulineDelta(horizon.texture.classUSDA);   // [-]
        if (isEqual(delta, NODATA))
            return NODATA;

        totalPorosity = std::clamp(totalPorosity / (1. - TRAPPED_AIR_FRACTION), MIN_POROSITY, MAX_POROSITY);
        refTotalPorosity = std::clamp(refTotalPorosity / (1. - TRAPPED_AIR_FRACTION), MIN_POROSITY, MAX_POROSITY);

        // n_c / n
        const double porosityRatio = totalPorosity / refTotalPorosity;

        // rho_c / rho = (1 - n_c) / (1 - n), at constant particle density
        const double bulkDensityRatio = (1.0 - totalPorosity) / (1.0 - refTotalPorosity);

        // Assouline (2006): Ksc/Ks = (n_c/n)^3 * (rho_c/rho)^(delta - 7)
        const double kSatRatio = porosityRatio * porosityRatio * porosityRatio
                                 * std::pow(bulkDensityRatio, delta - 7.0);

        return refKSat * std::clamp(kSatRatio, MIN_KSAT_RATIO, MAX_KSAT_RATIO);
    }


    int getHorizonIndex(const Crit3DSoil &soil, double depth)
    {
        return soil.getHorizonIndex(depth);
    }


    int getSoilLayerIndex(const std::vector<soil::Crit1DLayer> &soilLayers, double depth)
    {
       for (size_t index = 0; index < soilLayers.size(); ++index)
       {
           const double upperDepth = soilLayers[index].depth - soilLayers[index].thickness * 0.5;
           const double lowerDepth = soilLayers[index].depth + soilLayers[index].thickness * 0.5;

           if (depth >= upperDepth && depth <= lowerDepth)
               return int(index);
       }

       return NODATA;
    }


    /*!
     * \brief getFieldCapacity
     * \param horizon
     * \param unit [KPA | METER | CM]
     * \note author: Franco Zinoni
     * \return water potential at soil field capacity (with sign)
     */
    double getFieldCapacity(double clayContent, soil::units unit)
    {
        constexpr double fcMin = -10;                 /*!< [kPa] clay < 20% : sandy soils */
        constexpr double fcMax = -33;                 /*!< [kPa] clay > 50% : clay soils */

        constexpr double CLAYMIN = 20;
        constexpr double CLAYMAX = 50;

        double fieldCapacity;

        if (clayContent <= CLAYMIN)
            fieldCapacity = fcMin;
        else if (clayContent >= CLAYMAX)
            fieldCapacity = fcMax;
        else
        {
            const double clayFactor = (clayContent - CLAYMIN) / (CLAYMAX - CLAYMIN);
            fieldCapacity = fcMin + (fcMax - fcMin) * clayFactor;
        }

        if (unit == KPA)
            return fieldCapacity;
        else if (unit == METER)
            return kPaToMeters(fieldCapacity);
        else if (unit == CM)
            return kPaToCm(fieldCapacity);
        else
            return fieldCapacity;
    }


    /*!
     * \brief getWiltingPoint
     * \param unit
     * \return water potential at permanent wilting point for the plant
     */
    double getWiltingPoint(soil::units unit)
    {
        constexpr double WP = -1600;      // [kPa]

        if (unit == KPA)
            return WP;
        else if (unit == METER)
            return kPaToMeters(WP);
        else if (unit == CM)
            return kPaToCm(WP);
        else
            return WP;
    }


    /*!
     * \brief getHygroscopicHumidity
     * \param unit
     * \return water potential at soil hygroscopic humidity point
     */
    double getHygroscopicHumidity(soil::units unit)
    {
        constexpr double HH = -3000;      // [kPa]

        if (unit == KPA)
            return HH;
        else if (unit == METER)
            return kPaToMeters(HH);
        else if (unit == CM)
            return kPaToCm(HH);
        else
            return HH;
    }


    double kPaToMeters(double value)
    {
        return (value / GRAVITY);
    }

    double metersTokPa(double value)
    {
        return (value * GRAVITY);
    }

    double kPaToCm(double value)
    {
        return kPaToMeters(value) * 100;
    }

    double cmTokPa(double value)
    {
        return metersTokPa(value / 100);
    }


    /*!
     * \brief Compute degree of saturation from volumetric water content
     * \param theta [m3 m-3] volumetric water content
     * \param horizon pointer to Crit3DHorizon class
     * \return [-] degree of saturation
     */
    double degreeOfSatFromTheta(double theta, const Crit3DHorizon &horizon)
    {
        if (isEqual(theta, NODATA) ||
            isEqual(horizon.vanGenuchten.thetaS, NODATA) ||
            isEqual(horizon.vanGenuchten.thetaR, NODATA) ||
            horizon.vanGenuchten.thetaS <= horizon.vanGenuchten.thetaR)
            return NODATA;

        // check range
        if (theta >= horizon.vanGenuchten.thetaS)
            return 1;
        if (theta <= horizon.vanGenuchten.thetaR)
            return 0;

        return (theta - horizon.vanGenuchten.thetaR)
               / (horizon.vanGenuchten.thetaS - horizon.vanGenuchten.thetaR);
    }


    /*!
     * \brief Compute water potential from volumetric water content
     * \brief using modified Van Genuchten model (Ippisch, 2006)
     * \param theta     volumetric water content   [m3 m-3]
     * \param horizon   Crit3DHorizon class
     * \return water potential (positive in unsaturated conditions)   [kPa]
     *         0 if theta >= thetaS (saturation)
     *         MAX_WATER_POTENTIAL if theta <= thetaR (Se = 0, psi is infinite)
     *         NODATA if theta or the Van Genuchten parameters are not valid
     */
    double psiFromTheta(double theta, const Crit3DHorizon &horizon)
    {
        constexpr double MAX_WATER_POTENTIAL = 1.0e6;     // [kPa] about oven-dry

        const Crit3DVanGenuchten &vg = horizon.vanGenuchten;

        if (isEqual(theta, NODATA))
            return NODATA;

        if (isEqual(vg.thetaS, NODATA) || isEqual(vg.thetaR, NODATA) ||
            isEqual(vg.alpha, NODATA) || isEqual(vg.n, NODATA) ||
            isEqual(vg.m, NODATA) || isEqual(vg.sc, NODATA))
            return NODATA;

        if (vg.thetaS <= vg.thetaR || vg.alpha <= 0.0 || vg.n <= 0.0 ||
            vg.m <= 0.0 || vg.sc <= 0.0)
            return NODATA;

        // saturation
        if (theta >= vg.thetaS)
            return 0.0;

        // dry limit: theta -> 0, psi -> infinity
        if (theta <= vg.thetaR)
            return MAX_WATER_POTENTIAL;

        const double Se = degreeOfSatFromTheta(theta, horizon);                 // (0, 1)

        // Se * sc = (1 + (alpha * psi)^n)^-m   (modified VG, psi > he)
        const double temp = std::max(0.0, pow(1.0 / (Se * vg.sc), 1.0 / vg.m) - 1.0);
        const double psi = pow(temp, 1.0 / vg.n) / vg.alpha;

        return std::min(psi, MAX_WATER_POTENTIAL);
    }


    /*!
     * \brief Compute degree of saturation from signed water potential
     * \brief using modified Van Genuchten model
     * \param signPsi water potential       [kPa]
     * \param horizon
     * \return degree of saturation         [-]
     */
    double degreeOfSaturationFromSignPsi(double signPsi, const Crit3DHorizon &horizon)
    {
        if (signPsi >= 0.0)
            return 1.0;

        const double psi = std::fabs(signPsi);
        if (psi <=  horizon.vanGenuchten.he)
            return 1.0;

        const double degreeOfSaturation = pow(1.0 + pow(horizon.vanGenuchten.alpha * psi, horizon.vanGenuchten.n),
                        - horizon.vanGenuchten.m) / horizon.vanGenuchten.sc;

        return std::clamp(degreeOfSaturation, 0.0, 1.0);
    }


    /*!
     * \brief Compute volumetric water content from signed water potential
     * \param signPsi water potential       [kPa]
     * \param horizon
     * \return volumetric water content     [m3 m-3]
     */
    double thetaFromSignPsi(double signPsi, const Crit3DHorizon &horizon)
    {     
        const double Se = degreeOfSaturationFromSignPsi(signPsi, horizon);      // [-]

        const double theta = Se * (horizon.vanGenuchten.thetaS - horizon.vanGenuchten.thetaR) + horizon.vanGenuchten.thetaR;
        return theta;
    }


    /*!
     * \brief Compute hydraulic conductivity from degree of saturation
     * \brief using Mualem equation for modified Van Genuchten model (Ippisch et al., 2006)
     * closed form if m = 1 - 1/n, incomplete beta function (numerical) if m is free
     * \param Se: degree of saturation      [-]
     * \return hydraulic conductivity       [cm day-1]
     */
    double waterConductivity(double Se, const Crit3DHorizon &horizon)
    {
        if (isEqual(Se, NODATA))
            return NODATA;

        if (Se >= 1.)
            return horizon.waterConductivity.kSat;

        if (Se <= 0.0)
            return 0.0;

        const double m  = horizon.vanGenuchten.m;
        const double n  = horizon.vanGenuchten.n;
        const double sc = horizon.vanGenuchten.sc;

        double relativeTerm;
        if (std::fabs(m - (1. - 1. / n)) < EPSILON)
        {
            // restricted case: closed form
            const double numerator = 1.0 - std::pow(1.0 - std::pow(Se * sc, 1.0 / m), m);
            relativeTerm = numerator / horizon.waterConductivity.denominator_closed;
        }
        else
        {
            // free m: ratio of incomplete beta functions B(Y; m + 1/n, 1 - 1/n)
            const double p = m + 1. / n;
            const double numerator = interpolation::mualemIntegral(std::pow(Se * sc, 1. / m), p, n);
            relativeTerm = numerator / horizon.waterConductivity.denominator_free;
        }

        return horizon.waterConductivity.kSat * std::pow(Se, horizon.waterConductivity.l) * std::pow(relativeTerm, 2.0);
    }


    /*!
     * \brief Compute water conductivity from signed water potential
     * \param signPsi: water potential       [kPa]
     * \param horizon
     * \return water conductivity           [cm day-1]
     */
    double waterConductivityFromSignPsi(double signPsi, const Crit3DHorizon &horizon)
    {
        double theta = soil::thetaFromSignPsi(signPsi, horizon);
        double degreeOfSaturation = degreeOfSatFromTheta(theta, horizon);
        return waterConductivity(degreeOfSaturation, horizon);
    }


    /*!
     * \brief get water content corresponding to a specific water potential
     * \param psi: water potential  [kPa]
     * \param layer: pointer to Crit1DLayer class
     * \return water content        [mm]
     */
    double getWaterContentFromPsi(double psi, const Crit1DLayer &layer)
    {
        if (layer.horizonPtr == nullptr || isEqual(psi, NODATA) ||
            isEqual(layer.thickness, NODATA) || isEqual(layer.soilFraction, NODATA))
            return NODATA;

        double theta = soil::thetaFromSignPsi(-psi, *(layer.horizonPtr));
        if (isEqual(theta, NODATA))
            return NODATA;

        return theta * layer.thickness * layer.soilFraction * 1000.;
    }


    /*!
     * \brief get water content corresponding to a specific available water
     * \param availableWater    [-] (0: wilting point, 1: field capacity)
     * \param layer: Crit1DLayer class
     * \return  water content   [mm]
     */
    double getWaterContentFromAW(double availableWater, const Crit1DLayer& layer)
    {
        if (availableWater < 0)
            return layer.WP;

        else if (availableWater > 1)
            return layer.FC;

        else
            return layer.WP + availableWater * (layer.FC - layer.WP);
    }


    /*!
     * \brief getVolumetricWaterContent
     * \return [-] current volumetric water content
     * (accounting soil fraction)
     */
    double Crit1DLayer::getVolumetricWaterContent() const
    {
        if (isEqual(waterContent, NODATA) || thickness <= 0.0 || soilFraction <= 0.0)
            return NODATA;

        // thickness [m] -> mm
        double soilThickness = thickness * soilFraction * 1000.;

        return waterContent / soilThickness;
    }


    /*!
     * \brief return degree of saturation [-]
     */
    double Crit1DLayer::getDegreeOfSaturation() const
    {
        double theta = getVolumetricWaterContent();
        return degreeOfSatFromTheta(theta, *horizonPtr);
    }


    /*!
     * \brief get current water potential
     * \return water potential [kPa]
     */
    double Crit1DLayer::getWaterPotential() const
    {
        double theta = getVolumetricWaterContent();
        return psiFromTheta(theta, *horizonPtr);
    }


    /*!
     * \brief get current water conductivity
     * \return hydraulic conductivity   [cm day-1]
     */
    double Crit1DLayer::getWaterConductivity() const
    {
        double theta = getVolumetricWaterContent();
        double degreeOfSaturation = degreeOfSatFromTheta(theta, *horizonPtr);
        return waterConductivity(degreeOfSaturation, *horizonPtr);
    }


    /*!
    * \brief getUnitWeight
    * wet unit weight of the layer: fine earth + coarse fragments + water
    * \return unit weight [kN m-3], NODATA if data are missing
    */
    double Crit1DLayer::getUnitWeight() const
    {
        if (horizonPtr == nullptr || isEqual(waterContent, NODATA))
            return NODATA;

        if (isEqual(horizonPtr->bulkDensity, NODATA) || isEqual(horizonPtr->coarseFragments, NODATA))
            return NODATA;

        const double volWaterContent = getVolumetricWaterContent();        // [m3 m-3] of fine earth
        if (isEqual(volWaterContent, NODATA))
            return NODATA;

        const double soilFraction = horizonPtr->getSoilFraction();         // [-]

        const double dryDensity = horizonPtr->bulkDensity * soilFraction
                                  + QUARTZ_DENSITY * (1. - soilFraction);   // [g cm-3]
        const double theta = volWaterContent * soilFraction;                // [m3 m-3] of whole soil

        return (dryDensity + theta) * GRAVITY;                              // [kN m-3]
    }


    /*!
     * \brief computeSlopeStability
     * infinite slope model with suction stress (Lu & Godt) and positive pore pressure,
     * with tension cutoff on frictional resistance
     * \param slope         [-] rise / run
     * \param rootCohesion  [kPa]
     * \param verticalStress [kPa] total vertical stress at layer bottom (sum of layers above + current layer)
     * \return factor of safety FoS [-] (FoS < 1: unstable), NODATA if input is missing
     */
    double Crit1DLayer::computeSlopeStability(double slope, double rootCohesion, double verticalStress) const
    {
        if (horizonPtr == nullptr || depth <= 0.0)
            return NODATA;

        if (isEqual(waterPotential, NODATA))
            return NODATA;

        if (isEqual(horizonPtr->frictionAngle, NODATA) ||
            isEqual(horizonPtr->effectiveCohesion, NODATA) ||
            isEqual(slope, NODATA) || slope < 0.0 ||
            isEqual(rootCohesion, NODATA) || rootCohesion < 0.0 ||
            isEqual(verticalStress, NODATA) || verticalStress <= 0.0)
            return NODATA;

        const double frictionAngle = horizonPtr->frictionAngle * DEG_TO_RAD;        // [rad]

        // maximum: 88 degrees
        const double tanAngle = std::clamp(slope, EPSILON, tan(88. * DEG_TO_RAD));  // [-] tan(beta)

        const double sin2Angle = 2. * tanAngle / (1. + tanAngle * tanAngle);        // [-] sin(2*beta)
        const double tanFrictionAngle = tan(frictionAngle);                         // [-]

        const double frictionEffect = tanFrictionAngle / tanAngle;

        // suction stress [kPa]
        // water potential [kPa] is saved after soilFluxes computation (positive: unsaturated)
        double suctionStress = 0.0;

        if (waterPotential > 0.0)
        {
            const double degreeOfSaturation = getDegreeOfSaturation();
            if (isEqual(degreeOfSaturation, NODATA))
                return NODATA;
            suctionStress = -waterPotential * degreeOfSaturation;               // suction (Lu & Godt)
        }
        else
        {
            suctionStress = -waterPotential;                                    // positive pore pressure
        }

        const double cohesionEffect = 2 * (horizonPtr->effectiveCohesion + rootCohesion)
                                      / (verticalStress * sin2Angle);

        const double suctionEffect = 2 * suctionStress * tanFrictionAngle
                                     / (verticalStress * sin2Angle);

        // factor of safety (with tension cutoff on frictional resistance)
        return cohesionEffect + std::max(0.0, frictionEffect - suctionEffect);      // [-]
    }


    /*!
      * \brief estimate organic matter as function of depth
      * \param upperDepth: upper depth of soil layer [m]
      * \return organic matter [-]
      */
    double estimateOrganicMatter(double upperDepth)
    {
        if (isEqual(upperDepth, 0.0))
        {
            // Surface soil: 2%
            return 0.02;
        }

        if (upperDepth < 0.4)
        {
            // Topsoil: 1%
            return 0.01;
        }

        // Subsoil: minimum organic matter
        return MINIMUM_ORGANIC_MATTER;
    }


    /*!
     * \brief Set soil properties of one horizon starting from data in soil db
     * \brief it assumes that horizon.dbData and textureClassList are just loaded
     * \return true if soil properties are correct, false otherwise
     */
    bool setHorizon(Crit3DHorizon &horizon, const std::vector<Crit3DTextureClass> &textureClassList,
                    const std::vector<Crit3DGeotechnicsClass> &geotechnicsClassList,
                    const Crit3DFittingOptions &fittingOptions, std::string &errorStr)
    {
        errorStr = "";

        // depth [cm]->[m]
        if (!isEqual(horizon.dbData.upperDepth, NODATA) &&
            !isEqual(horizon.dbData.lowerDepth, NODATA) &&
            horizon.dbData.upperDepth >= 0.0 &&
            horizon.dbData.lowerDepth > horizon.dbData.upperDepth)
        {
            horizon.upperDepth = horizon.dbData.upperDepth / 100.0;
            horizon.lowerDepth = horizon.dbData.lowerDepth / 100.0;
        }
        else
        {
            errorStr += "wrong depth";
            return false;
        }

        // sand, silt, clay [%]
        horizon.texture.sand = horizon.dbData.sand;
        horizon.texture.silt = horizon.dbData.silt;
        horizon.texture.clay = horizon.dbData.clay;

        if (!isEqual(horizon.texture.sand, NODATA) &&
            !isEqual(horizon.texture.silt, NODATA) &&
            !isEqual(horizon.texture.clay, NODATA) &&
            horizon.texture.sand >= 0.0 && horizon.texture.silt >= 0.0 && horizon.texture.clay >= 0.0 &&
            std::fabs((horizon.texture.sand + horizon.texture.silt + horizon.texture.clay) - 1.0) <= 0.02)
        {
            horizon.texture.sand *= 100.0;
            horizon.texture.silt *= 100.0;
            horizon.texture.clay *= 100.0;
        }

        // texture
        horizon.texture.classUSDA = soil::getUSDATextureClass(horizon.texture);
        if (horizon.texture.classUSDA == NODATA)
        {
            if (! isEqual(horizon.texture.sand, NODATA) || ! isEqual(horizon.texture.silt, NODATA) || ! isEqual(horizon.texture.clay, NODATA))
            {
                errorStr = "sand+silt+clay <> 100";
            }
            return false;
        }

        if (horizon.texture.classUSDA < 1 || horizon.texture.classUSDA >= int(textureClassList.size()))
        {
            errorStr = "textureClassList out of range for USDA class";
            return false;
        }

        horizon.texture.classNameUSDA = textureClassList[horizon.texture.classUSDA].classNameUSDA;
        horizon.texture.classNL = soil::getNLTextureClass(horizon.texture);

        // coarse fragments: from percentage to fraction [0-1]
        if (!isEqual(horizon.dbData.coarseFragments, NODATA) &&
            horizon.dbData.coarseFragments >= 0.
            && horizon.dbData.coarseFragments < 100.)
        {
            horizon.coarseFragments = horizon.dbData.coarseFragments / 100.0;
        }
        else
        {
            // default: no coarse fragment
            horizon.coarseFragments = 0.0;
        }

        // organic matter: from percentage to fraction [0-1]
        if (!isEqual(horizon.dbData.organicMatter, NODATA) &&
            horizon.dbData.organicMatter >= 0.0
            && horizon.dbData.organicMatter < 100.0)
        {
            horizon.organicMatter = horizon.dbData.organicMatter / 100.0;
        }
        else
        {
            horizon.organicMatter = estimateOrganicMatter(horizon.upperDepth);
        }

        // assign default parameters from texture class
        horizon.vanGenuchten = textureClassList[horizon.texture.classUSDA].vanGenuchten;
        horizon.waterConductivity = textureClassList[horizon.texture.classUSDA].waterConductivity;
        horizon.Driessen = textureClassList[horizon.texture.classNL].Driessen;

        // CHECK
        const bool hasValidBulkDensity =
            !isEqual(horizon.dbData.bulkDensity, NODATA)
            && horizon.dbData.bulkDensity > 0.0 && horizon.dbData.bulkDensity < QUARTZ_DENSITY;

        const bool hasValidThetaSat =
            !isEqual(horizon.dbData.thetaSat, NODATA)
            && horizon.dbData.thetaSat > 0.0  && horizon.dbData.thetaSat < 1.0;

        // bulk density [g cm-3]
        horizon.bulkDensity = NODATA;
        if (hasValidBulkDensity)
        {
            horizon.bulkDensity = horizon.dbData.bulkDensity;
        }
        else
        {
            if (hasValidThetaSat)
                horizon.bulkDensity = soil::estimateBulkDensity(horizon, horizon.dbData.thetaSat / (1.0 - TRAPPED_AIR_FRACTION));
            else
                horizon.bulkDensity = soil::estimateBulkDensity(horizon, NODATA);
        }

        // theta sat [m3 m-3]
        if (hasValidThetaSat)
        {
            horizon.vanGenuchten.thetaS = horizon.dbData.thetaSat;
        }
        else
        {
            horizon.vanGenuchten.thetaS = NODATA;

            // theta sat from bulk density
            const double totalPorosity = soil::estimateTotalPorosity(horizon, horizon.bulkDensity);

            if (!isEqual(totalPorosity, NODATA))
            {
                const double satPorosity = totalPorosity * (1.0 - TRAPPED_AIR_FRACTION);
                horizon.vanGenuchten.thetaS = std::clamp(satPorosity, MIN_POROSITY, MAX_POROSITY);
            }

        }

        // water retention curve fitting
        if (fittingOptions.useWaterRetentionData && horizon.dbData.waterRetention.size() > 0)
        {
            if (fittingWaterRetentionCurve(horizon, fittingOptions))
            {
                // bulk density from fitted theta sat
                if (! hasValidBulkDensity)
                {
                    horizon.bulkDensity = soil::estimateBulkDensity(horizon, horizon.vanGenuchten.thetaS / (1.0 - TRAPPED_AIR_FRACTION));
                }
            }
        }

        // Mualem denominators (always, after optional fitting)
        const double m = horizon.vanGenuchten.m;
        const double n = horizon.vanGenuchten.n;
        const double sc = horizon.vanGenuchten.sc;
        const double Y = std::pow(sc, 1. / m);

        horizon.waterConductivity.denominator_closed = 1.0 - std::pow(1.0 - Y, m);

        const double p = m + 1. / n;
        const double q = 1. - 1. / n;
        if (Y >= 1.0 - EPSILON && q > 0.)
            horizon.waterConductivity.denominator_free = std::tgamma(p) * std::tgamma(q) / std::tgamma(p + q);   // complete beta
        else
            horizon.waterConductivity.denominator_free = interpolation::mualemIntegral(Y, p, n);

        // Ksat = saturated water conductivity [cm day-1]
        double refKSat = soil::estimateSaturatedConductivity(horizon, horizon.vanGenuchten.thetaS);

        if (isEqual(horizon.dbData.kSat, NODATA) || horizon.dbData.kSat <= 0.0)
        {
            // if refKSat is not available, kSat keeps the texture-class default
            if (! isEqual(refKSat, NODATA))
                horizon.waterConductivity.kSat = refKSat;
        }
        else
        {
            if (isEqual(refKSat, NODATA))
                horizon.waterConductivity.kSat = horizon.dbData.kSat;
            else
            {
                // check db ksat value with reference
                if (horizon.dbData.kSat < (refKSat / 100.))
                {
                    horizon.waterConductivity.kSat = refKSat / 100.;
                    errorStr = "Ksat is out of class limits.";
                }
                else if (horizon.dbData.kSat > (refKSat * 100.))
                {
                    horizon.waterConductivity.kSat = refKSat * 100.;
                    errorStr = "Ksat is out of class limits.";
                }
                else
                    horizon.waterConductivity.kSat = horizon.dbData.kSat;
            }
        }

        horizon.CEC = 50.0;
        horizon.PH = 7.7;

        // USCS: Unified Soil Classification System
        horizon.texture.classUSCS = getUSCSClass(horizon);

        const bool hasValidUSCS = horizon.texture.classUSCS >= 1 &&
                                  horizon.texture.classUSCS < int(geotechnicsClassList.size());

        // parameters for slope stability
        if (!isEqual(horizon.dbData.effectiveCohesion, NODATA))
        {
            horizon.effectiveCohesion = horizon.dbData.effectiveCohesion;
        }
        else if (hasValidUSCS)
        {
            horizon.effectiveCohesion = geotechnicsClassList[horizon.texture.classUSCS].effectiveCohesion;
        }

        if (!isEqual(horizon.dbData.frictionAngle, NODATA))
        {
            horizon.frictionAngle = horizon.dbData.frictionAngle;
        }
        else if (hasValidUSCS)
        {
            horizon.frictionAngle = geotechnicsClassList[horizon.texture.classUSCS].frictionAngle;
        }

        horizon.fieldCapacity = soil::getFieldCapacity(horizon.texture.clay, soil::KPA);
        horizon.wiltingPoint = soil::getWiltingPoint(soil::KPA);
        horizon.hygroscopicHumidity = soil::getHygroscopicHumidity(soil::KPA);

        horizon.waterContentSAT = horizon.vanGenuchten.thetaS * horizon.getSoilFraction();
        horizon.waterContentFC = soil::thetaFromSignPsi(horizon.fieldCapacity, horizon) * horizon.getSoilFraction();
        horizon.waterContentWP = soil::thetaFromSignPsi(horizon.wiltingPoint, horizon) * horizon.getSoilFraction();
        horizon.waterContentHH = soil::thetaFromSignPsi(horizon.hygroscopicHumidity, horizon) * horizon.getSoilFraction();
        horizon.waterContentThetaR = horizon.vanGenuchten.thetaR * horizon.getSoilFraction();

        return true;
    }


    /*!
     * \brief fit water retention curve of the horizon
     * \brief using data in water_retention table in soil db
     * \return true if success, false otherwise
     */
    bool fittingWaterRetentionCurve(Crit3DHorizon &horizon, const Crit3DFittingOptions &fittingOptions)
    {
        unsigned int nrObsValues = unsigned(horizon.dbData.waterRetention.size());

        if (! fittingOptions.useWaterRetentionData || nrObsValues == 0)
        {
            // nothing to do
            return true;
        }

        if (fittingOptions.waterRetentionCurve != MODIFIEDVANGENUCHTEN)
        {
            // TODO other functions
            return false;
        }

        // search theta max
        double psiMin = 10000;      // [kpa]
        double thetaMax = 0;        // [m3 m-3]
        for (unsigned int i = 0; i < nrObsValues; i++)
        {
            psiMin = std::min(psiMin, horizon.dbData.waterRetention[i].water_potential);
            thetaMax = std::max(thetaMax, horizon.dbData.waterRetention[i].water_content);
        }

        // add theta sat if minimum observed value is greater than 5 kPa
        bool addThetaSat = ((thetaMax < horizon.vanGenuchten.thetaS) && (psiMin > 5));

        // set nr parameters
        int functionCode;
        unsigned int nrParameters;

        if (fittingOptions.mRestriction)
        {
            functionCode = FUNCTION_CODE_MODIFIED_VAN_GENUCHTEN_RESTRICTED;
            nrParameters = 5;
        }
        else
        {
            functionCode = FUNCTION_CODE_MODIFIED_VAN_GENUCHTEN;
            nrParameters = 6;
        }

        // set values
        unsigned int nrValues = nrObsValues;
        unsigned int firstIndex = 0;
        if (addThetaSat)
        {
            nrValues++;
            firstIndex = 1;
        }

        // check nr values (tollerato un grado di libertà)
        if (nrValues < (nrParameters-1))
            return false;

        std::vector<double> x(nrValues, NODATA);
        std::vector<double> y(nrValues, NODATA);

        if (addThetaSat)
        {
            x[0] = 0.0;
            y[0] = horizon.vanGenuchten.thetaS;
        }
        for (unsigned int i = 0; i < nrObsValues; i++)
        {
            // water potential must be positive
            x[i + firstIndex] = horizon.dbData.waterRetention[i].water_potential;
            y[i + firstIndex] = horizon.dbData.waterRetention[i].water_content;
        }

        // set parameters
        std::vector<double> param(nrParameters, NODATA);
        std::vector<double> pmin(nrParameters, NODATA);
        std::vector<double> pmax(nrParameters, NODATA);
        std::vector<double> pdelta(nrParameters, NODATA);

        // water content at saturation [m3 m-3]
        param[0] = horizon.vanGenuchten.thetaS;
        pmin[0] = horizon.vanGenuchten.thetaR;
        pmax[0] = 1;

        // water content residual [m3 m-3]
        param[1] = horizon.vanGenuchten.thetaR;
        pmin[1] = 0;
        pmax[1] = std::max(0.1, horizon.vanGenuchten.thetaR * 2);

        // air entry [kPa]
        param[2] = horizon.vanGenuchten.he;
        if (fittingOptions.airEntryFixed)
        {
            pmin[2] = horizon.vanGenuchten.he;
            pmax[2] = horizon.vanGenuchten.he;
        }
        else
        {
            double heMin = 0.01;                            // kPa
            double heMax = 10.0;                            // kPa

            // search air entry interval
            if (! addThetaSat)
            {
                for (unsigned int i = 0; i < nrObsValues; i++)
                {
                    double delta = (thetaMax - horizon.dbData.waterRetention[i].water_content);
                    double psi = horizon.dbData.waterRetention[i].water_potential;
                    if (delta <= 0.0002)
                    {
                       heMin = std::max(heMin, psi);
                    }
                    if (delta >= 0.002)
                    {
                       heMax = std::min(heMax, psi);
                    }
                }
            }

            if (heMin >= heMax)
            { heMin = 0.01; heMax = 10.0; }

            pmin[2] = heMin;
            pmax[2] = heMax;
        }

        // Van Genuchten alpha parameter [kPa-1]
        param[3] = horizon.vanGenuchten.alpha;
        pmin[3] = 0.01;
        pmax[3] = 10;

        // Van Genuchten n parameter [-]
        param[4] = horizon.vanGenuchten.n;
        if (fittingOptions.mRestriction)
        {
            pmin[4] = 1.0001;
            pmax[4] = 10;
        }
        else
        {
            pmin[4] = 0.01;
            pmax[4] = 10;

            // Van Genuchten m parameter (restricted: 1-1/n) [-]
            param[5] = horizon.vanGenuchten.m;
            pmin[5] = 0.01;
            pmax[5] = 1;
        }

        for (unsigned int i = 0; i < nrParameters; i++)
        {
            pdelta[i] = (pmax[i]-pmin[i]) * 0.001;
        }

        int nrIterations = 200;
        if (! interpolation::fittingMarquardt(pmin.data(), pmax.data(), param.data(), pdelta.data(), signed(nrParameters),
                                             nrIterations, EPSILON, functionCode, x.data(), y.data(), signed(nrValues)) )
            return false;

        // assign parameters
        horizon.vanGenuchten.thetaS = param[0];
        horizon.vanGenuchten.thetaR = param[1];

        horizon.vanGenuchten.he = param[2];
        horizon.vanGenuchten.alpha = param[3];
        horizon.vanGenuchten.n = param[4];

        if (fittingOptions.mRestriction)
        {
            horizon.vanGenuchten.m = 1 - 1 / horizon.vanGenuchten.n;
        }
        else
        {
            horizon.vanGenuchten.m = param[5];
        }

        horizon.vanGenuchten.sc = pow(1 + pow(horizon.vanGenuchten.alpha * horizon.vanGenuchten.he, horizon.vanGenuchten.n), -horizon.vanGenuchten.m);

        return true;
    }


    // Compares two Crit3DWaterRetention according to water_potential
    bool sortWaterPotential(const Crit3DWaterRetention &first, const Crit3DWaterRetention &second)
    {
        return (first.water_potential < second.water_potential);
    }


    bool Crit3DSoil::setSoilLayers(double layerThicknessMin, double geometricFactor,
                                   std::vector<Crit1DLayer> &soilLayers, std::string &myError)
    {
        soilLayers.clear();

        // layer 0: surface
        soilLayers.resize(1);
        soilLayers[0].depth = 0.0;
        soilLayers[0].thickness = 0.0;

        // layer > 0: soil
        double upperDepth = 0.0;                        // [m]
        double currentThickness = layerThicknessMin;     // [m]

        while ((totalDepth - upperDepth) >= 0.001)
        {
            // minimum 1 cm
            currentThickness = std::max(0.01, currentThickness);

            Crit1DLayer newLayer;
            newLayer.thickness = round(currentThickness*100) / 100;
            newLayer.depth = upperDepth + newLayer.thickness * 0.5;

            // last layer: thickness reduced
            if ((upperDepth + newLayer.thickness) > totalDepth)
            {
                newLayer.thickness = totalDepth - upperDepth;
                newLayer.depth = upperDepth + newLayer.thickness/2;
            }

            // get soil horizon
            int horizonIndex = getHorizonIndex(newLayer.depth);
            if (horizonIndex == NODATA)
            {
                myError = "No horizon defined for depth:" + std::to_string(newLayer.depth);
                return false;
            }

            // set layer properties from soil horizon
            Crit3DHorizon* horizonPointer = &(horizon[horizonIndex]);
            if (! newLayer.setLayer(horizonPointer))
            {
                return false;
            }

            soilLayers.push_back(newLayer);

            // update depth
            upperDepth += newLayer.thickness;
            currentThickness *= geometricFactor;
        }

        if (! isEqual(upperDepth, totalDepth))
        {
            totalDepth = upperDepth;
        }

        return true;
    }

}

