#ifndef SOIL_H
#define SOIL_H

    #include "commonConstants.h"
    #include "basicMath.h"
    #include <string>
    #include <vector>

    namespace soil {

        constexpr double MINIMUM_ORGANIC_MATTER = 0.005;    /*!< [-] organic matter fraction  */
        constexpr double MIN_POROSITY = 0.05;               /*!< physical lower bound for soil [m3 m-3]  */
        constexpr double MAX_POROSITY = 0.95;               /*!< physical upper bound for soil [m3 m-3]  */
        constexpr double TRAPPED_AIR_FRACTION = 0.05;       /*!< [-] fraction of total porosity remaining air-filled at saturation */

        enum units {METER, KPA, CM};

        enum soilVariable {soilWaterContentSat, soilWaterContentFC,
                           soilWaterContentWP, soilWaterContentUI,
                           soilWaterPotentialFC, soilWaterPotentialWP
                          };


        // ---------------------------------------------------------------
        // Data structures
        // ---------------------------------------------------------------

        struct Crit3DWaterRetention
        {
            double water_potential;             /*!<  [kPa]      */
            double water_content;               /*!<  [m3 m-3]   */
        };


        /*! horizon data as read from the soil database (original units) */
        class Crit3DHorizonDbData
        {
        public:
            int horizonNr;
            double upperDepth, lowerDepth;      /*!<   [cm]         */
            double sand, silt, clay;            /*!<   [%]          */
            double coarseFragments;             /*!<   [%]          */
            double organicMatter;               /*!<   [%]          */
            double bulkDensity;                 /*!<   [g cm-3]     */
            double thetaSat;                    /*!<   [m3 m-3]     */
            double kSat;                        /*!<   [cm day-1]   */
            double effectiveCohesion;           /*!<   [kPa]        */
            double frictionAngle;               /*!<   [degrees]    */

            std::vector <Crit3DWaterRetention> waterRetention;

            Crit3DHorizonDbData();
        };


        class Crit3DTexture
        {
        public:
            double sand;                        /*!<   [%]  */
            double silt;                        /*!<   [%]  */
            double clay;                        /*!<   [%]  */
            int classUSDA;
            int classNL;
            int classUSCS;                      /*!<   Unified Soil Classification System */

            std::string classNameUSDA;

            Crit3DTexture();

            /*!
             * \brief computes USDA and NL texture classes
             * \param sand, silt, clay [%]
             */
            Crit3DTexture(double sand, double silt, double clay);
        };


        class Crit3DVanGenuchten
        {
        public:
            double alpha;                   /*!<  [kPa-1] Van Genuchten parameter */
            double n;                       /*!<  [-] Van Genuchten parameter */
            double m;                       /*!<  [-] Van Genuchten parameter (restricted: 1-1/n) */
            double he;                      /*!<  [kPa] air potential (modified VG - Ippisch, 2006) */
            double sc;                      /*!<  [-] reduction factor (modified VG - Ippisch, 2006) */
            double thetaR;                  /*!<  [m3 m-3] residual volumetric water content */
            double thetaS;                  /*!<  [m3 m-3] volumetric water content at saturation */
            double refThetaS;               /*!<  [m3 m-3] reference volumetric water content at saturation */

            Crit3DVanGenuchten();
        };


        class Crit3DGeotechnicsClass
        {
        public:
            double effectiveCohesion;       /*!<  [kPa] soil effective cohesion */
            double frictionAngle;           /*!<  [degrees] soil friction angle */

            Crit3DGeotechnicsClass();
        };


        /*! Driessen parameters for empirical infiltration model
         *  van Keulen, Wolf, 1986 */
        class Crit3DDriessen
        {
        public:
            double k0;                      /*!<   [cm day-1] saturated hydraulic conductivity */
            double maxSorptivity;           /*!<   [cm day-1/2] maximum sorptivity (sorptivity of a completely dry matrix) */
            double gravConductivity;        /*!<   [cm day-1] infiltration due to gravitational force */

            Crit3DDriessen();
        };


        class Crit3DWaterConductivity
        {
        public:
            double kSat;                    /*!<   [cm day-1] saturated conductivity  */
            double l;                       /*!<   [-] tortuosity parameter (Van Genuchten - Mualem)  */
            double denominator_closed;      /*!<   [-] denominator Mualem closed form */
            double denominator_free;        /*!<   [-] denominator Mualem free parameters */

            Crit3DWaterConductivity();
        };


        /*! default hydraulic parameters of a texture class */
        class Crit3DTextureClass
        {
        public:
            Crit3DVanGenuchten vanGenuchten;
            Crit3DWaterConductivity waterConductivity;
            Crit3DDriessen Driessen;
            std::string classNameUSDA;
        };


        class Crit3DHorizon
        {
        public:
            double upperDepth, lowerDepth;      /*!<  [m]       */
            double coarseFragments;             /*!<  [-] 0-1   */
            double organicMatter;               /*!<  [-] 0-1   */
            double bulkDensity;                 /*!<  [g cm-3]  */
            double effectiveCohesion;           /*!<  [kPa]     */
            double frictionAngle;               /*!<  [degrees] */

            // water potential (with sign)
            double fieldCapacity;               /*!<  [kPa]     */
            double wiltingPoint;                /*!<  [kPa]     */
            double hygroscopicHumidity;         /*!<  [kPa]     */

            // volumetric water content (accounting soil fraction)
            double waterContentSAT;             /*!<  [m3 m-3]  */
            double waterContentFC;              /*!<  [m3 m-3]  */
            double waterContentWP;              /*!<  [m3 m-3]  */
            double waterContentHH;              /*!<  [m3 m-3]  */
            double waterContentThetaR;          /*!<  [m3 m-3]  */

            double PH;                          /*!<  [-]       */
            double CEC;                         /*!<  [meq/100g]*/

            Crit3DHorizonDbData dbData;
            Crit3DTexture texture;
            Crit3DVanGenuchten vanGenuchten;
            Crit3DWaterConductivity waterConductivity;
            Crit3DDriessen Driessen;
            Crit3DGeotechnicsClass geotechnics;

            Crit3DHorizon();

            /*! \return [-] fraction of fine soil (1 - coarse fragments) */
            double getSoilFraction() const
            {
                if(isEqual(coarseFragments, NODATA))
                    return 1.0;
                else
                    return (1.0 - coarseFragments);
            }
        };


        class Crit1DLayer
        {
        public:
            double depth;               /*!<   [m] depth of the layer center */
            double thickness;           /*!<   [m] */
            double soilFraction;        /*!<   [-] fraction of soil (1 - coarse fragment fraction) */

            double waterContent;        /*!<   [mm] */
            double waterPotential;      /*!<   [kPa] water potential (psi) saved after soilFluxes computation (positive: unsaturated) */

            double SAT;                 /*!<   [mm] water content at saturation  */
            double FC;                  /*!<   [mm] water content at field capacity */
            double WP;                  /*!<   [mm] water content at wilting point  */
            double HH;                  /*!<   [mm] water content at hygroscopic humidity */
            double critical;            /*!<   [mm] water content at critical point for water movement (typical FC)  */
            double maxInfiltration;     /*!<   [mm]  */
            double flux;                /*!<   [mm]  */
            double factorOfSafety;      /*!<   [-]  factor of safety (FoS) - if FoS < 1 the slope is unstable */

            Crit3DHorizon *horizonPtr;

            Crit1DLayer();

            bool setLayer(Crit3DHorizon *horizonPointer);

            double getVolumetricWaterContent() const;       /*!< [m3 m-3] */
            double getDegreeOfSaturation() const;           /*!< [-]      */
            double getWaterPotential() const;               /*!< [kPa] positive in unsaturated conditions */
            double getWaterConductivity() const;            /*!< [cm day-1] */
            double getUnitWeight() const;                   /*!< [kN m-3] */

            double computeSlopeStability(double slope, double rootCohesion, double verticalStress) const;
        };


        class Crit3DSoil
        {
        public:
            int id;
            std::string code;
            std::string name;

            double totalDepth;          /*!<  [m]  */

            std::vector <Crit3DHorizon> horizon;

            Crit3DSoil() { cleanSoil(); }

            void initialize(const std::string &soilCode, int nrHorizons);
            void cleanSoil();
            bool addHorizon(int indexHorizon, const Crit3DHorizon &newHorizon);
            bool deleteHorizon(int indexHorizon);

            int nrHorizons() const { return int(horizon.size()); }
            int lastHorizon() const { return int(horizon.size()) - 1; }

            /*! \param depth [m]  \return horizon index, NODATA if not found */
            int getHorizonIndex(double depth) const;

            bool setSoilLayers(double layerThicknessMin, double geometricFactor,
                               std::vector<Crit1DLayer> &soilLayers, std::string &myError);
        };


        class Crit3DFittingOptions
        {
        public:
            int waterRetentionCurve;
            bool useWaterRetentionData;
            bool airEntryFixed;
            bool mRestriction;

            Crit3DFittingOptions();
        };


        // ---------------------------------------------------------------
        // Texture classification
        // ---------------------------------------------------------------

        int getUSDATextureClass(const Crit3DTexture &texture);
        int getUSDATextureClass(double sand, double silt, double clay);

        int getNLTextureClass(const Crit3DTexture &texture);
        int getNLTextureClass(double sand, double silt, double clay);

        int getUSCSClass(const Crit3DHorizon &horizon);


        // ---------------------------------------------------------------
        // Index lookup
        // ---------------------------------------------------------------

        int getHorizonIndex(const Crit3DSoil &soil, double depth);
        int getSoilLayerIndex(const std::vector<Crit1DLayer> &soilLayers, double depth);


        // ---------------------------------------------------------------
        // Reference water potentials and unit conversions
        // ---------------------------------------------------------------

        double getFieldCapacity(double clayContent, soil::units unit);
        double getWiltingPoint(soil::units unit);
        double getHygroscopicHumidity(soil::units unit);

        double kPaToMeters(double value);
        double metersTokPa(double value);

        double kPaToCm(double value);
        double cmTokPa(double value);


        // ---------------------------------------------------------------
        // Water retention and conductivity (modified Van Genuchten - Mualem)
        // ---------------------------------------------------------------

        double degreeOfSatFromTheta(double theta, const Crit3DHorizon &horizon);
        double psiFromTheta(double theta, const Crit3DHorizon &horizon);
        double degreeOfSaturationFromSignPsi(double signPsi, const Crit3DHorizon &horizon);
        double thetaFromSignPsi(double signPsi, const Crit3DHorizon &horizon);
        double waterConductivityFromSignPsi(double signPsi, const Crit3DHorizon &horizon);

        double waterConductivity(double Se, const Crit3DHorizon &horizon);

        /*! \param psi [kPa] water potential, positive in unsaturated conditions  \return [mm] */
        double getWaterContentFromPsi(double psi, const Crit1DLayer &layer);

        /*! \param availableWater [-] (0: wilting point, 1: field capacity)  \return [mm] */
        double getWaterContentFromAW(double availableWater, const Crit1DLayer &layer);


        // ---------------------------------------------------------------
        // Pedotransfer estimates
        // ---------------------------------------------------------------

        double estimateOrganicMatter(double upperDepth);
        double estimateParticleDensity(double organicMatter);
        double estimateBulkDensity(const Crit3DHorizon &horizon, double totalPorosity);
        double estimateSaturatedConductivity(const Crit3DHorizon &horizon, double totalPorosity);
        double estimateTotalPorosity(const Crit3DHorizon &horizon, double bulkDensity);


        // ---------------------------------------------------------------
        // Horizon setup and fitting
        // ---------------------------------------------------------------

        bool setHorizon(Crit3DHorizon &horizon, const std::vector<Crit3DTextureClass> &textureClassList,
                        const std::vector<Crit3DGeotechnicsClass> &geotechnicsClassList,
                        const Crit3DFittingOptions &fittingOptions, std::string &errorStr);

        bool fittingWaterRetentionCurve(Crit3DHorizon &horizon, const Crit3DFittingOptions &fittingOptions);

        /*! comparator: sorts water retention data by increasing water potential */
        bool sortWaterPotential(const Crit3DWaterRetention &first, const Crit3DWaterRetention &second);
    }


#endif // SOIL_H
