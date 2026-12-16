#ifndef CROP_H
#define CROP_H

    #include <string>
    #include <array>
    #include <vector>
    #include "crit3dDate.h"
    #include "root.h"
    #include "soil.h"

    enum speciesType {HERBACEOUS_ANNUAL, HERBACEOUS_PERENNIAL, HORTICULTURAL, GRASS, TREE, FALLOW, FALLOW_ANNUAL, BARESOIL};

    inline constexpr std::array<speciesType, 8> ALL_CROP_SPECIES = {
        HERBACEOUS_ANNUAL, HERBACEOUS_PERENNIAL, HORTICULTURAL, GRASS, TREE, FALLOW, FALLOW_ANNUAL, BARESOIL};

    /*!
     * degree days computation method
     * DD_AVERAGE: (tmin + tmax) / 2 with horizontal cut-off (CRITERIA standard)
     * DD_SINGLE_SINE: single sine method with horizontal cut-off (Baskerville & Emin, 1969)
     */
    enum degreeDaysMethodType {DD_AVERAGE, DD_SINGLE_SINE};

    /*!
     * \brief The Crit3DCrop class
     */
    class Crit3DCrop
    {
        public:

        std::string idCrop;
        std::string name;
        speciesType type;

        Crit3DRoot roots;

        /*!
         * crop cycle
         */
        int sowingDoy;
        int doyStartSenescence;
        int plantCycle;
        double LAImin, LAImax, LAIgrass;
        double LAIcurve_a, LAIcurve_b;
        double thermalThreshold;
        double upperThermalThreshold;
        double degreeDaysIncrease, degreeDaysDecrease, degreeDaysEmergence;

        /*!
         * water need
         */
        double kcMax;                               /*!< [-] maximum crop coefficient */
        int psiLeaf;                                /*!< [cm] maximum water suction potential */
        double stressTolerance;                     /*!< [-] */
        double fRAW;                                /*!< [-] fraction of Readily Available Water */

        /*!
         * irrigation parameters
         */
        int irrigationShift;                        /*!< [days] */
        double irrigationVolume;                    /*!< [mm] */
        int degreeDaysStartIrrigation, degreeDaysEndIrrigation;
        int doyStartIrrigation, doyEndIrrigation;
        double maxSurfacePuddle;                    /*!< [mm] */

        /*!
         * variables
         */
        double degreeDays;
        bool isLiving;
        bool isEmerged;
        double LAI;
        double LAIpreviousDay;
        double LAIstartSenescence;
        int daysSinceIrrigation;

        std::vector<double> layerTranspiration;
        std::vector<bool> isLayerStressed;

        Crit3DCrop();

        void clear();

        int getDaysFromSowing(int doy) const;
        bool isInsideTypicalCycle(int doy) const;

        bool isBareSoil() const
        { return (type == BARESOIL); }

        bool isWaterSurplusResistant() const
        { return (idCrop == "RICE"); }

        bool isSowingCrop() const {
            return (type == HERBACEOUS_ANNUAL
                   || type == HORTICULTURAL); }

        bool isRootStatic() const;
        bool isPerennialCrop() const;

        double getDailyDegreeIncrease(double tmin, double tmax, degreeDaysMethodType ddMethod) const;

        void initialize(double latitude, unsigned int nrLayers, double totalSoilDepth, int currentDoy);
        bool needReset(const Crit3DDate &myDate, double latitude, double waterTableDepth);
        void resetCrop(unsigned int nrLayers);

        bool updateLAI(double latitude, unsigned int nrLayers, int currentDoy);
        void updateRootDepth(double currentDD, double waterTableDepth);
        double computeRootLength(double currentDD, double waterTableDepth) const;

        void computeRootLength3D(double currentDD, double totalSoilDepth);

        double getSimpleLAI(double degreeDays, double latitude, int currentDoy) const;

        double computeLAI(double degreeDays) const;

        bool dailyUpdate(const Crit3DDate &myDate, double latitude, const std::vector<soil::Crit1DLayer> &soilLayers,
                         double tmin, double tmax, double waterTableDepth, std::string &errorStr,
                         degreeDaysMethodType ddMethod = DD_AVERAGE);

        bool restore(const Crit3DDate &myDate, double latitude, const std::vector<soil::Crit1DLayer> &soilLayers,
                     double currentWaterTable, std::string &myError);

        double getCoveredSurfaceFraction() const;

        double getMaxEvaporation(double ET0) const;

        double getMaxTranspiration(double ET0) const;

        double getSurfaceWaterPonding() const;

        double getCropWaterDeficit(const std::vector<soil::Crit1DLayer> & soilLayers);

        double computeTranspiration(const double maxTranspiration, const std::vector<soil::Crit1DLayer>& soilLayers,
                                    double& transpStressOnly, double& transpExcessOnly);

        bool checkParameters(std::string &errorStr) const;
    };


    double getDegreeDaysAverage(double tmin, double tmax, double tBase, double tUpper);
    double getDegreeDaysSingleSine(double tmin, double tmax, double tBase, double tUpper);

    speciesType getCropType(std::string cropType, bool &isOk);
    std::string getCropTypeString(speciesType cropType);

#endif // CROP_H
