#ifdef CUDA_ENABLED
    #include "gpusolver.h"
#endif

#include <cstring>
#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <cassert>

#include "cpusolver.h"
#include "water.h"
#include "soilPhysics.h"
#include "heat.h"


// [m] 0.01 mm
#define EPSILON_METER 0.00001


namespace soilFluxes3D::v2
{
    extern __cudaMngd Solver* solver;
    extern __cudaMngd nodesData_t nodeGrid;
    extern __cudaMngd balanceData_t balanceDataCurrentPeriod, balanceDataWholePeriod, balanceDataCurrentTimeStep, balanceDataPreviousTimeStep;
    extern __cudaMngd simulationFlags_t simulationFlags;
}

using namespace soilFluxes3D::v2;
using namespace soilFluxes3D::v2::Soil;
using namespace soilFluxes3D::v2::Math;
using namespace soilFluxes3D::v2::Heat;


namespace soilFluxes3D::v2::Water
{
    /*!
     * \brief initializes the water balance variables
     * \return Ok/Error
     */
    SF3Derror_t initializeWaterBalance()
    {
        if(!nodeGrid.isInitialized)
            return SF3Derror_t::MemoryError;

        const double currentWC = computeTotalWaterContent();
        balanceDataWholePeriod.waterStorage = currentWC;
        balanceDataCurrentPeriod.waterStorage = currentWC;
        balanceDataCurrentTimeStep.waterStorage = currentWC;
        balanceDataPreviousTimeStep.waterStorage = currentWC;

        balanceDataCurrentTimeStep.waterSinkSource = 0.;
        balanceDataPreviousTimeStep.waterSinkSource = 0.;
        balanceDataCurrentPeriod.waterSinkSource = 0.;
        balanceDataWholePeriod.waterSinkSource = 0.;

        balanceDataCurrentTimeStep.waterMBR = 0.;
        balanceDataWholePeriod.waterMBR = 0.;

        balanceDataCurrentTimeStep.waterMBE = 0.;
        balanceDataWholePeriod.waterMBE = 0.;

        //Reset link water flows
        for (u8_t linkIndex = 0; linkIndex < maxTotalLink; ++linkIndex)
            hostReset(nodeGrid.linkData[linkIndex].waterFlowSum, nodeGrid.nrNodes);

        //Reset boundary water flows
        hostReset(nodeGrid.boundaryData.waterFlowSum, nodeGrid.nrNodes);

        return SF3Derror_t::SF3Dok;
    }

    /*!
     * \brief computes the total water content
     * \return total water content [m3]
     */
    double computeTotalWaterContent()
    {
        if(! nodeGrid.isInitialized)
            return -1;

        double sum = 0.0;

        __parforop(__ompStatus, +, sum)
        for (SF3Duint_t idx = 0; idx < nodeGrid.nrNodes; ++idx)
        {
            double theta;
            if (nodeGrid.surfaceFlag[idx])
            {
                theta = SF3Dmax(nodeGrid.waterData.pressureHead[idx] - nodeGrid.z[idx], 0.0);
            }
            else
            {
                theta = computeNodeTheta(idx);
                if(simulationFlags.computeHeat && simulationFlags.computeHeatVapor)
                {
                    const double h = nodeGrid.waterData.pressureHead[idx] - nodeGrid.z[idx];
                    theta += computeNodeVaporThetaV(idx, h, getNodeMeanTemperature(idx));
                }
            }
            sum += theta * nodeGrid.size[idx];
        }

        return sum;
    }

    /*!
     * \brief computes the mass balance error of the current time step
     * \param deltaT    [s]
     */
    void computeCurrentMassBalance(double deltaT)
    {
        balanceData_t currentBalance = balanceDataCurrentTimeStep;

        // [m3]
        currentBalance.waterStorage = computeTotalWaterContent();
        // [m3]
        const double deltaStorage = currentBalance.waterStorage - balanceDataPreviousTimeStep.waterStorage;
        // [m3]
        currentBalance.waterSinkSource = computeWaterSinkSourceFlowsSum(deltaT);
        //[ m3]
        currentBalance.waterMBE = deltaStorage - currentBalance.waterSinkSource;

        // minimum reference water storage [m3] as % of current storage
        const double timePercentage = 0.001 * SF3Dmax(deltaT, 30.0) / HOUR_SECONDS;
        double minRefWaterStorage = currentBalance.waterStorage * timePercentage;
        // [m3] minimum 1 liter
        minRefWaterStorage = SF3Dmax(minRefWaterStorage, 0.001);

        // Reference water [m3] for computation of mass balance error ratio
        // when the water sink/source is too low, use the reference water storage
        const double referenceWater = SF3Dmax(std::fabs(currentBalance.waterSinkSource), minRefWaterStorage);

        currentBalance.waterMBR = currentBalance.waterMBE / referenceWater;

        balanceDataCurrentTimeStep = currentBalance;
    }

    /*!
     * \brief computes sum of water sink/source flows
     * \param deltaT    [s]
     * \return sum of water sink/source [m3]
     */
    double computeWaterSinkSourceFlowsSum(double deltaT)
    {
        double sum = 0.;

        __parforop(__ompStatus, +, sum)
        for (SF3Duint_t idx = 0; idx < nodeGrid.nrNodes; ++idx)
            if(nodeGrid.waterData.waterFlow[idx] != 0)
                sum += nodeGrid.waterData.waterFlow[idx] * deltaT;

        return sum;
    }


    void updateWaterBalanceDataWholePeriod()
    {
        balanceDataWholePeriod.waterSinkSource += balanceDataCurrentPeriod.waterSinkSource;
        double deltaStoragePeriod = balanceDataCurrentTimeStep.waterStorage - balanceDataCurrentPeriod.waterStorage;
        double deltaStorageHistorical = balanceDataCurrentTimeStep.waterStorage - balanceDataWholePeriod.waterStorage;

        balanceDataCurrentPeriod.waterMBE = deltaStoragePeriod - balanceDataCurrentPeriod.waterSinkSource;
        balanceDataWholePeriod.waterMBE = deltaStorageHistorical - balanceDataWholePeriod.waterSinkSource;

        double referenceWater = SF3Dmax(0.001, std::fabs(balanceDataWholePeriod.waterSinkSource));
        balanceDataWholePeriod.waterMBR = balanceDataWholePeriod.waterMBE / referenceWater;

        balanceDataCurrentPeriod.waterStorage = balanceDataCurrentTimeStep.waterStorage;
        balanceDataCurrentPeriod.waterSinkSource = 0.;
    }

    /*!
     * \brief evalutate the current water balance
     * \param approxNr number of iteration performed
     * \param bestMBRerror best mass balance ratio error achieved in the previous iterations
     * \param parameters solver parameters
     * \return evaluations of water balance
     */
    balanceResult_t evaluateWaterBalance(u8_t approxNr, double& bestMBRerror, double deltaT, SolverParameters& parameters)
    {
        computeCurrentMassBalance(deltaT);

        double currMBRerror = std::fabs(balanceDataCurrentTimeStep.waterMBR);

        // critical error
        if (! std::isfinite(currMBRerror))
        {
            if(deltaT > parameters.deltaTmin)
            {
                parameters.deltaTcurr = SF3Dmax(parameters.deltaTcurr * 0.5, parameters.deltaTmin);
                return balanceResult_t::stepHalved;
            }
            else if (approxNr > 0)
            {
                restoreBestStep(deltaT);
                acceptStep(deltaT);
                return balanceResult_t::stepAccepted;
            }
            else
            {
                return balanceResult_t::stepNan;
            }
        }

        // the error is less than the required threshold
        if(currMBRerror < parameters.MBRThreshold)
        {
            acceptStep(deltaT);

            // increases time step if the mass balance error is low and Courant is below the threshold
            if( approxNr < 3
                && currMBRerror < parameters.MBRThreshold * 0.1
                && nodeGrid.CourantWater < parameters.CourantWaterThreshold )
                parameters.deltaTcurr = SF3Dmin(parameters.deltaTmax, parameters.deltaTcurr * 2);

            return balanceResult_t::stepAccepted;
        }

        // store best step
        if (approxNr == 0 || currMBRerror < bestMBRerror)
        {
            std::memcpy(nodeGrid.waterData.bestPressureHead, nodeGrid.waterData.pressureHead, nodeGrid.nrNodes * sizeof(double));
            bestMBRerror = currMBRerror;
        }

        // error gets worse (the system is unstable) or it is last approximation
        if (currMBRerror > (bestMBRerror * parameters.instabilityFactor) || approxNr == (parameters.maxApproximationsNumber - 1))
        {
            if(deltaT > parameters.deltaTmin)
            {
                parameters.deltaTcurr = SF3Dmax(parameters.deltaTcurr * 0.5, parameters.deltaTmin);
                return balanceResult_t::stepHalved;
            }

            restoreBestStep(deltaT);
            acceptStep(deltaT);
            return balanceResult_t::stepAccepted;
        }

        return balanceResult_t::stepRefused;
    }


    void acceptStep(double deltaT)
    {
        /*! set current time step balance data as the previous one */
        balanceDataPreviousTimeStep.waterStorage = balanceDataCurrentTimeStep.waterStorage;
        balanceDataPreviousTimeStep.waterSinkSource = balanceDataCurrentTimeStep.waterSinkSource;

        /*! update balance data of current period */
        balanceDataCurrentPeriod.waterSinkSource += balanceDataCurrentTimeStep.waterSinkSource;

        /*! update sum of flow */
        __parfor(__ompStatus)
        for (SF3Duint_t nodeIndex = 0; nodeIndex < nodeGrid.nrNodes; ++nodeIndex)
        {
            //Update link flows
            for(u8_t linkIndex = 0; linkIndex < maxTotalLink; ++linkIndex)
                updateLinkFlux(nodeIndex, linkIndex, deltaT);

            //Update boundary flow
            if (nodeGrid.boundaryData.boundaryType[nodeIndex] != boundaryType_t::NoBoundary)
                nodeGrid.boundaryData.waterFlowSum[nodeIndex] += nodeGrid.boundaryData.waterFlowRate[nodeIndex] * deltaT;
        }
    }

    void restoreBestStep(double deltaT)
    {
        std::memcpy(nodeGrid.waterData.pressureHead, nodeGrid.waterData.bestPressureHead, nodeGrid.nrNodes * sizeof(double));

        __parfor(__ompStatus)
        for (SF3Duint_t nodeIndex = 0; nodeIndex < nodeGrid.nrNodes; ++nodeIndex)
            if(!nodeGrid.surfaceFlag[nodeIndex])
            {
                nodeGrid.waterData.saturationDegree[nodeIndex] = computeNodeSe(nodeIndex);
                nodeGrid.waterData.waterConductivity[nodeIndex] = computeNodeK(nodeIndex);
            }

        updateBoundaryWaterData(deltaT);
        computeCurrentMassBalance(deltaT);
    }


    __cudaSpec void updateLinkFlux(SF3Duint_t nodeIndex, u8_t linkIndex, double deltaT)
    {
        if(nodeGrid.linkData[linkIndex].linkType[nodeIndex] == linkType_t::NoLink)
            return;

        const SF3Duint_t linkedNodeIndex = nodeGrid.linkData[linkIndex].linkIndex[nodeIndex];
        const double matrixValue = getMatrixElement(nodeIndex, linkedNodeIndex);

        nodeGrid.linkData[linkIndex].waterFlowSum[nodeIndex] += matrixValue * (nodeGrid.waterData.pressureHead[nodeIndex]
                                                                               - nodeGrid.waterData.pressureHead[linkedNodeIndex]) * deltaT;
    }


    void computeCapacity(VectorCPU& vectorC)
    {
        __parfor(__ompStatus)
        for (SF3Duint_t nodeIndex = nodeGrid.nrSurfaceNodes; nodeIndex < nodeGrid.nrNodes; ++nodeIndex)
        {
            // hydraulic conductivity
            nodeGrid.waterData.waterConductivity[nodeIndex] = computeNodeK(nodeIndex);

            // capacity vector
            const double dThetadH = computeNode_dTheta_dH(nodeIndex);
            vectorC.values[nodeIndex] = nodeGrid.size[nodeIndex] * dThetadH;

            if(simulationFlags.computeHeat && simulationFlags.computeHeatVapor)
            {
                vectorC.values[nodeIndex] += nodeGrid.size[nodeIndex]
                                             * computeNodedThetaVdH(nodeIndex, getNodeMeanTemperature(nodeIndex), dThetadH);
            }
        }
    }


    __cudaSpec bool computeLinkFluxes(double& matrixElement, SF3Duint_t& matrixIndex, SF3Duint_t nodeIndex,
                                      u8_t linkIndex, u8_t approxNum, double deltaT, double lateralVerticalRatio,
                                      linkType_t linkType, meanType_t meanType)
    {
        if(nodeGrid.linkData[linkIndex].linkType[nodeIndex] == linkType_t::NoLink)
            return false;

        SF3Duint_t linkedNodeindex = nodeGrid.linkData[linkIndex].linkIndex[nodeIndex];
        const bool isNodeSoil = ! nodeGrid.surfaceFlag[nodeIndex];
        const bool isLinkedSoil = ! nodeGrid.surfaceFlag[linkedNodeindex];

        const double flowArea = nodeGrid.linkData[linkIndex].interfaceArea[nodeIndex];

        if (isNodeSoil && isLinkedSoil)
        {
            matrixElement = redistribution(nodeIndex, linkedNodeindex, lateralVerticalRatio, flowArea, linkType, meanType);
        }
        else if(! isNodeSoil  && ! isLinkedSoil)
        {
            matrixElement = runoffConductance(nodeIndex, linkedNodeindex, approxNum, deltaT, flowArea);
        }
        else
        {
            matrixElement = infiltration(nodeIndex, linkedNodeindex, deltaT, flowArea, meanType);
        }

        matrixIndex = linkedNodeindex;

        // heat
        if(simulationFlags.computeHeat && isNodeSoil && isLinkedSoil)
        {
            const double thermalLiquidFlux = computeThermalLiquidFlux(nodeIndex, linkIndex, processType::Water);
            nodeGrid.waterData.invariantFluxes[nodeIndex] += thermalLiquidFlux;

            // vapor
            if(simulationFlags.computeWater && simulationFlags.computeHeatVapor)
            {
                const double thermalVaporFlux = computeThermalVaporFlux(nodeIndex, linkIndex, processType::Water) / WATER_DENSITY;
                nodeGrid.waterData.invariantFluxes[nodeIndex] += thermalVaporFlux;
            }
        }

        return (matrixElement != 0.0);
    }


    /*!
     * \brief runoffConductance
     * Compute the surface runoff conductance between two adjacent nodes
     * using the Manning-Strickler equation (diffusive wave approximation).
     * The conductance K_{ij} is defined such that the volumetric flux between nodes i and j:
     * Q_{ij} = K_{ij} * Delta H
     * where Delta H = |H_i - H_j| is the hydraulic head difference.
     * Hydraulic heads are time-averaged using a Crank-Nicolson scheme
     * \param deltaT:   [s] Time step
     * \param flowSide: [m] Length of the shared cell face (flow-face width)
     * \return Surface runoff conductance K_{ij} [m² s⁻¹]
     */
    __cudaSpec double runoffConductance(SF3Duint_t i, SF3Duint_t j, u8_t approxNum, double deltaT, double flowSide)
    {
        // -------------------------
        // 1. temporal averaging (Crank-Nicolson)
        // -------------------------

        // total water potential [m]
        double Hi = 0.5 * (nodeGrid.waterData.pressureHead[i] + nodeGrid.waterData.oldPressureHead[i]);
        double Hj = 0.5 * (nodeGrid.waterData.pressureHead[j] + nodeGrid.waterData.oldPressureHead[j]);

        if (approxNum == 0)
        {
            // rainfall predictor coefficient (first approximation)
            if (nodeGrid.waterData.waterFlow[i] > 0)
                Hi += 0.5 * nodeGrid.waterData.waterFlow[i] * deltaT / nodeGrid.size[i];

            if (nodeGrid.waterData.waterFlow[j] > 0)
                Hj += 0.5 * nodeGrid.waterData.waterFlow[j] * deltaT / nodeGrid.size[j];
        }

        // -------------------------
        // 2. topographic control
        // -------------------------

        const double zi = nodeGrid.z[i] + nodeGrid.waterData.pond[i];
        const double zj = nodeGrid.z[j] + nodeGrid.waterData.pond[j];

        const double Hmax = SF3Dmax(Hi, Hj);
        const double zmax = SF3Dmax(zi, zj);

        // height of free water surface [m]
        const double Hs = Hmax - zmax;
        if (Hs <= EPSILON_METER)
            return 0.0;

        // -------------------------
        // 3. geometry
        // -------------------------

        const double dxy = nodeDistance2D(i, j);            // [m]
        if (dxy <= 0.0)
            return 0.0;

        // [m2] interface area
        if (flowSide <= 0.0)
            return 0.0;

        // [s m-1/3] Manning roughness
        const double roughness = 0.5 * (nodeGrid.soilSurfacePointers[i].surfacePtr->roughness +
                                  nodeGrid.soilSurfacePointers[j].surfacePtr->roughness);
        if (roughness <= 0.0)
            return 0.0;

        // -------------------------
        // 4. Manning diffusive-wave (Picard linearization)
        // -------------------------
        // Q = (1/n) * w * Hs^(5/3) * sqrt(dH/d)  =>  K = Q/dH = w * Hs^(5/3) / (n * sqrt(d * dH))
        // Hi, Hj are built from the previous iterate, so the sqrt(dH) term is lagged (Picard):
        // the system stays linear in the current approximation and converges to full Manning.

        const double dH    = std::fabs(Hi - Hj);                     // [m]
        const double dHreg = SF3Dmax(dH, 0.001);                // [m]

        const double A = flowSide * Hs;                         // [m²]

        // cbrt is equivalent to pow(H_s, 2/3)
        const double Hs_2_3 = cbrt(Hs * Hs);

        const double coeff = Hs_2_3 / (roughness * std::sqrt(dxy * dHreg));
        const double Kij = A * coeff;                           // [m² s⁻¹]


        // -------------------------
        // 5. Courant
        // -------------------------
        // [m s-1] mean velocity consistent with the computed flux: v = Q / A = Kij * dH / A
        // equals the Manning velocity Hs^(2/3)*sqrt(dH/d)/n  for dH >= 1 mm

        const double v = dH * coeff;                            // [m s⁻¹]

        nodeGrid.waterData.partialCourantWater[i] = SF3Dmax(nodeGrid.waterData.partialCourantWater[i], v * deltaT / dxy);

        // Surface runoff conductance [m² s⁻¹]
        return Kij;
    }


    __cudaSpec double infiltration(SF3Duint_t i, SF3Duint_t j, double deltaT, double flowArea, meanType_t meanType)
    {
        SF3Duint_t surfNodeIndex = i;
        SF3Duint_t soilNodeIndex = j;
        if (nodeGrid.surfaceFlag[j])
        {
            surfNodeIndex = j;
            soilNodeIndex = i;
        }

        const double cellDistance = nodeGrid.z[surfNodeIndex] - nodeGrid.z[soilNodeIndex];
        soilData_t& soilData = *(nodeGrid.soilSurfacePointers[soilNodeIndex].soilPtr);

        double boundaryFactor = 1.;
        switch(nodeGrid.boundaryData.boundaryType[soilNodeIndex])
        {
            case boundaryType_t::Urban:
                boundaryFactor = 0.33;
                break;
            case boundaryType_t::Road:
                return 0.;
            default:
                break;
        }

        // the soil node is saturated
        if(nodeGrid.waterData.pressureHead[soilNodeIndex] > nodeGrid.z[surfNodeIndex])
            return (soilData.K_sat * boundaryFactor * flowArea) / cellDistance;

        const double surfH = 0.5 * (nodeGrid.waterData.pressureHead[surfNodeIndex] + nodeGrid.waterData.oldPressureHead[surfNodeIndex]);
        const double soilH = 0.5 * (nodeGrid.waterData.pressureHead[soilNodeIndex] + nodeGrid.waterData.oldPressureHead[soilNodeIndex]);

        // [m] surface water at the beginning of the time step
        const double initialSurfaceWater = SF3Dmax(nodeGrid.waterData.oldPressureHead[surfNodeIndex] - nodeGrid.z[surfNodeIndex], 0.);

        // [m] net water input/output of the surface node during the time step:
        // rain (+), evaporation and runoff boundary (-), already limited in updateBoundaryWaterData
        const double netBoundaryWater = nodeGrid.waterData.waterFlow[surfNodeIndex] * deltaT / nodeGrid.size[surfNodeIndex];

        // [m] maximum water available for infiltration in the time step
        const double surfaceWater = SF3Dmax(0., initialSurfaceWater + netBoundaryWater);

        // [m s-1]
        const double maxInfRate = surfaceWater / deltaT;

        // 0.001 mm/hour
        if(maxInfRate < 2.8e-10)
            return 0.;

        const double dH = SF3Dmax(surfH - soilH, 1e-12);
        const double maxK = maxInfRate * (cellDistance / dH);
        const double meanK = computeMean(soilData.K_sat, nodeGrid.waterData.waterConductivity[soilNodeIndex], meanType);

        return (SF3Dmin(boundaryFactor * meanK, maxK) * flowArea) / cellDistance;
    }


    __cudaSpec double redistribution(SF3Duint_t i, SF3Duint_t j, double lateralVerticalRatio, double flowArea, linkType_t linkType, meanType_t meanType)
    {
        double k_i = nodeGrid.waterData.waterConductivity[i];
        double k_j = nodeGrid.waterData.waterConductivity[j];

        double cellDistance;
        if(linkType == linkType_t::Lateral)
        {
            // horizontal
            cellDistance = nodeDistance3D(i, j);
            k_i *= lateralVerticalRatio;
            k_j *= lateralVerticalRatio;
        }
        else
        {
            // vertical
            cellDistance = std::fabs(nodeGrid.z[i] - nodeGrid.z[j]);
        }

        const double meanK = computeMean(k_i, k_j, meanType);
        return (meanK * flowArea) / cellDistance;
    }


    double JacobiWaterCPU(VectorCPU& vectorX, VectorCPU& vectorNewX, const MatrixCPU& matrixA, const VectorCPU& vectorB)
    {
        double sumNorm = 0;

        #pragma omp parallel for if(__ompStatus) schedule(static) reduction(+:sumNorm)
        for(SF3Duint_t row = 0; row < matrixA.numRows; ++row)
        {
            double x_new = vectorB.values[row];

            const u8_t nrCols = matrixA.numColsInRow[row];
            for(u8_t col = 1; col < nrCols; ++col)
            {
                const SF3Duint_t index = matrixA.columnIndeces[row][col];
                const double A = matrixA.values[row][col];
                x_new -= A * vectorX.values[index];
            }

            // check surface hydraulic head (it must be >= z_i)
            const double z_i = nodeGrid.z[row];
            if (row < nodeGrid.nrSurfaceNodes)
                x_new = std::max(x_new, z_i);

            const double x_old = vectorX.values[row];
            double currentNorm = std::fabs(x_new - x_old);

            const double psi = std::fabs(x_new - z_i);
            if (psi > 1.)
                currentNorm *= (1. / psi);
            
            sumNorm += currentNorm;
            vectorNewX.values[row] = x_new;
        }

        std::swap(vectorNewX.values, vectorX.values);

        return sumNorm / matrixA.numRows;
    }


    double GaussSeidelWaterCPU(VectorCPU& vectorX, const MatrixCPU &matrixA, const VectorCPU& vectorB)
    {
        double currentNorm = -1, infinityNorm = -1;

        for (SF3Duint_t row = 0; row < matrixA.numRows; ++row)
        {
            double newCurrValue = vectorB.values[row];
            for (u8_t col = 1; col < matrixA.numColsInRow[row]; ++col)
                newCurrValue -= matrixA.values[row][col] * vectorX.values[matrixA.columnIndeces[row][col]];

            if(nodeGrid.surfaceFlag[row] && newCurrValue < nodeGrid.z[row])
                newCurrValue = nodeGrid.z[row];

            currentNorm = std::fabs(newCurrValue - vectorX.values[row]);
            vectorX.values[row] = newCurrValue;

            const double psi = std::fabs(newCurrValue - nodeGrid.z[row]);
            if(psi > 1.)
                currentNorm /= psi;

            if(currentNorm > infinityNorm)
                infinityNorm = currentNorm;
        }

        return infinityNorm;
    }


    void updateBoundaryWaterData(double deltaT)
    {
        std::memset(nodeGrid.boundaryData.waterFlowRate, 0, nodeGrid.nrNodes * sizeof(double));

        if(simulationFlags.computeHeat)
        {
            std::memset(nodeGrid.waterData.invariantFluxes, 0, nodeGrid.nrNodes * sizeof(double));
        }

        // Surface water evaporation is accumulated in a separate buffer and applied after the parallel loop:
        // writing it directly on the upper (surface) node races with the
        // initialization/boundary update of that same node, executed by another thread.
        const bool computeSurfEvap = simulationFlags.computeHeat && simulationFlags.computeHeatVapor;
        static std::vector<double> surfaceEvaporation;
        if(computeSurfEvap)
            surfaceEvaporation.assign(nodeGrid.nrSurfaceNodes, 0.);

        __parfor(__ompStatus)
        for (SF3Duint_t nodeIdx = 0; nodeIdx < nodeGrid.nrNodes; ++nodeIdx)
        {
            // initialize flow: water sink/source
            nodeGrid.waterData.waterFlow[nodeIdx] = nodeGrid.waterData.waterSinkSource[nodeIdx];

            // check on surface negative flux (i.e. evaporation)
            if (nodeGrid.surfaceFlag[nodeIdx] && nodeGrid.waterData.waterFlow[nodeIdx] < 0)
            {
                const double avgH = 0.5 * (nodeGrid.waterData.pressureHead[nodeIdx] + nodeGrid.waterData.oldPressureHead[nodeIdx]);
                const double h_s = SF3Dmax(0., avgH - nodeGrid.z[nodeIdx]);                       // [m]
                const double maxSurfaceFlux = -h_s * nodeGrid.size[nodeIdx] / deltaT;             // [m3 s-1]
                nodeGrid.waterData.waterFlow[nodeIdx] = SF3Dmax(nodeGrid.waterData.waterFlow[nodeIdx], maxSurfaceFlux);
            }

            if(nodeGrid.boundaryData.boundaryType[nodeIdx] == boundaryType_t::NoBoundary)
                continue;

            switch(nodeGrid.boundaryData.boundaryType[nodeIdx])
            {
                case boundaryType_t::Runoff:
                {
                    const double avgH = 0.5 * (nodeGrid.waterData.pressureHead[nodeIdx] + nodeGrid.waterData.oldPressureHead[nodeIdx]);

                    const double hs = SF3Dmax(0., avgH - (nodeGrid.z[nodeIdx] + nodeGrid.waterData.pond[nodeIdx]));
                    if(hs < EPSILON_RUNOFF)
                        break;

                    // Maximum flow available during the time step [m3 s-1]
                    const double maxFlow = (hs * nodeGrid.size[nodeIdx]) / deltaT;

                    //Manning equation
                    assert(nodeGrid.surfaceFlag[nodeIdx]);
                    const double v = std::pow(hs, 2./3.) * std::sqrt(nodeGrid.boundaryData.boundarySlope[nodeIdx]) / nodeGrid.soilSurfacePointers[nodeIdx].surfacePtr->roughness;

                    const double valFlow = hs * v * nodeGrid.boundaryData.boundarySize[nodeIdx];
                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = -SF3Dmin(valFlow, maxFlow);
                    break;
                }
                case boundaryType_t::FreeDrainage:
                    //Darcy unit gradient (use link node up)
                    assert(nodeGrid.linkData[0].linkType[nodeIdx] != linkType_t::NoLink);
                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = - nodeGrid.waterData.waterConductivity[nodeIdx] * nodeGrid.linkData[0].interfaceArea[nodeIdx];
                    break;

                case boundaryType_t::FreeLateralDrainage:
                    //Darcy gradient = slope
                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = - nodeGrid.waterData.waterConductivity[nodeIdx] * nodeGrid.boundaryData.boundarySize[nodeIdx]
                                                                            * nodeGrid.boundaryData.boundarySlope[nodeIdx] * solver->getLVRatio();
                    break;

                case boundaryType_t::PrescribedTotalWaterPotential:
                {
                    const double L = 1.0;                               // [m]
                    const double boundaryZ = nodeGrid.z[nodeIdx] - L;

                    const double boundaryPsi = nodeGrid.boundaryData.prescribedWaterPotential[nodeIdx] - boundaryZ;

                    const double boundaryK = (boundaryPsi >= 0)  ? nodeGrid.soilSurfacePointers[nodeIdx].soilPtr->K_sat
                                                    : computeMualemSoilConductivity(*(nodeGrid.soilSurfacePointers[nodeIdx].soilPtr), computeNodeSe_fromPsi(nodeIdx, std::fabs(boundaryPsi)));

                    const double meanK = computeMean(boundaryK, nodeGrid.waterData.waterConductivity[nodeIdx], solver->getMeanType());
                    const double dH = nodeGrid.boundaryData.prescribedWaterPotential[nodeIdx] - nodeGrid.waterData.pressureHead[nodeIdx];

                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = meanK * nodeGrid.boundaryData.boundarySize[nodeIdx] * (dH / L);
                    break;
                }
                case boundaryType_t::HeatSurface:
                {
                    if(!simulationFlags.computeHeat || !simulationFlags.computeHeatVapor)
                        break;

                    const double area = nodeGrid.linkData[0].interfaceArea[nodeIdx];             // [m2]

                    // surface water evaporation only if the upper node is a surface node
                    const bool isUpLinked = (nodeGrid.linkData[0].linkType[nodeIdx] != linkType_t::NoLink);
                    const SF3Duint_t upIndex = isUpLinked ? nodeGrid.linkData[0].linkIndex[nodeIdx] : noDataU;
                    const bool hasSurfaceUp = isUpLinked
                                              && upIndex < nodeGrid.nrSurfaceNodes
                                              && nodeGrid.surfaceFlag[upIndex];

                    const double surfaceWaterFraction = hasSurfaceUp ? getNodeSurfaceWaterFraction(upIndex) : 0.;

                    // [m3 s-1]
                    double soilEvaporation = computeNodeAtmosphericLatentVaporFlux(nodeIdx) / WATER_DENSITY * area;

                    if(surfaceWaterFraction > 0.)
                    {
                        soilEvaporation *= (1. - surfaceWaterFraction);

                        // [m3 s-1] potential flux: the limit on available water is applied
                        // after the loop, on the total flow of the surface node
                        const double surfEvaporation = surfaceWaterFraction * computeNodeAtmosphericLatentSurfaceWaterFlux(upIndex)
                                                       / WATER_DENSITY * area;
                        #pragma omp atomic
                        surfaceEvaporation[upIndex] += surfEvaporation;
                    }

                    const soilData_t& soil = *(nodeGrid.soilSurfacePointers[nodeIdx].soilPtr);
                    const double theta = computeNodeTheta(nodeIdx);
                    const double maxFlux = nodeGrid.size[nodeIdx] / deltaT;                       // [m3 s-1] per unit theta

                    soilEvaporation = (soilEvaporation < 0.) ? SF3Dmax(soilEvaporation, -(theta - soil.Theta_r) * maxFlux)
                                                             : SF3Dmin(soilEvaporation,  (soil.Theta_s - theta) * maxFlux);

                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = soilEvaporation;
                    break;
                }
                case boundaryType_t::Culvert:
                {
                    if(nodeGrid.culvertPtr[nodeIdx] == nullptr)
                        continue;

                    const double culvertHeight = nodeGrid.culvertPtr[nodeIdx]->height;
                    const double culvertWidth = nodeGrid.culvertPtr[nodeIdx]->width;
                    const double culvertRoughness = nodeGrid.culvertPtr[nodeIdx]->roughness;
                    const double culvertSlope = nodeGrid.boundaryData.boundarySlope[nodeIdx];
                    const double avgH = (nodeGrid.waterData.pressureHead[nodeIdx] + nodeGrid.waterData.oldPressureHead[nodeIdx]) * 0.5;
                    const double waterLevel = avgH - nodeGrid.z[nodeIdx];
                    double flow = 0.;

                    if(waterLevel >= 1.5 * culvertHeight)
                    {
                        //Pressure flow (Hazen-Williams equation) (roughness = 70. - rough concrete)
                        const double equivalentDiameter = std::sqrt(4. * culvertWidth * culvertHeight / PI);
                        flow = (70. * std::pow(culvertSlope, 0.54)) * std::pow(equivalentDiameter, 2.63) / 3.591;
                    }
                    else if(waterLevel >= culvertHeight)
                    {
                        //Mixed flow: open channel and pressure
                        const double wettedPerimeter = culvertWidth + 2. * culvertHeight;
                        const double hydraulicRadius = nodeGrid.boundaryData.boundarySize[nodeIdx] / wettedPerimeter;

                        //Maximum Mannig flow [m3 s-1]
                        const double ManningFlow = (nodeGrid.boundaryData.boundarySize[nodeIdx] / culvertRoughness) * std::sqrt(culvertSlope) * std::pow(hydraulicRadius, 2./3.);
                        //Pressure flow (Hazen-Williams equation) (roughness = 70. - rough concrete)
                        const double equivalentDiameter = std::sqrt(4. * culvertWidth * culvertHeight / PI);
                        const double pressureFlow = (70. * std::pow(culvertSlope, 0.54)) * std::pow(equivalentDiameter, 2.63) / 3.591;

                        const double weight = (waterLevel - culvertHeight) / (0.5 * culvertHeight);
                        flow = weight * pressureFlow + (1. - weight) * ManningFlow;
                    }
                    else if(waterLevel > nodeGrid.waterData.pond[nodeIdx])
                    {
                        // Open channel flow
                        const double boundaryArea = culvertWidth * waterLevel;
                        const double wettedPerimeter = culvertWidth + 2. * waterLevel;
                        const double hydraulicRadius = boundaryArea / wettedPerimeter;

                        flow = (boundaryArea / culvertRoughness) * std::sqrt(culvertSlope) * std::pow(hydraulicRadius, 2./3.);
                    }

                    const double hAvail = SF3Dmax(0., waterLevel - nodeGrid.waterData.pond[nodeIdx]);
                    flow = SF3Dmin(flow, hAvail * nodeGrid.size[nodeIdx] / deltaT);
                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = -flow;
                    break;
                }
                default:
                    nodeGrid.boundaryData.waterFlowRate[nodeIdx] = 0.;
                    assert(false);
                    break;
            }

            if(std::fabs(nodeGrid.boundaryData.waterFlowRate[nodeIdx]) < DBL_EPSILON)
                nodeGrid.boundaryData.waterFlowRate[nodeIdx] = 0.;
            else
                nodeGrid.waterData.waterFlow[nodeIdx] += nodeGrid.boundaryData.waterFlowRate[nodeIdx];
        }

        // Apply the surface water evaporation (all other writes on surface nodes are completed)
        if(computeSurfEvap)
        {
            __parfor(__ompStatus)
            for (SF3Duint_t surfIdx = 0; surfIdx < nodeGrid.nrSurfaceNodes; ++surfIdx)
            {
                double surfEvap = surfaceEvaporation[surfIdx];

                if(surfEvap < 0.)
                {
                    // [m3 s-1] maximum outflow: surface water available in the time step
                    const double avgH = 0.5 * (nodeGrid.waterData.pressureHead[surfIdx]
                                               + nodeGrid.waterData.oldPressureHead[surfIdx]);

                    const double maxOutFlow = SF3Dmax(0., avgH - nodeGrid.z[surfIdx])
                                              * nodeGrid.size[surfIdx] / deltaT;

                    // waterFlow already contains sink/source (rain, limited evaporation) and boundary (runoff):
                    // the net total flow must not drop below -maxOutFlow
                    const double residualCapacity = SF3Dmax(0., maxOutFlow + nodeGrid.waterData.waterFlow[surfIdx]);
                    surfEvap = SF3Dmax(surfEvap, -residualCapacity);
                }

                if(std::fabs(surfEvap) < DBL_EPSILON)
                    continue;

                // keep boundary flow rate (and its cumulated sum) consistent with the total flow
                if(nodeGrid.boundaryData.boundaryType[surfIdx] != boundaryType_t::NoBoundary)
                    nodeGrid.boundaryData.waterFlowRate[surfIdx] += surfEvap;

                nodeGrid.waterData.waterFlow[surfIdx] += surfEvap;
            }
        }
    }


    __cudaSpec double getMatrixElement(SF3Duint_t rowIndex, SF3Duint_t columnIndex)
    {
        #ifdef CUDA_ENABLED
            switch(solver->getSolverType())
            {
                case solverType::CPU:
                    return solver->getMatrixElementValue<CPUSolver>(rowIndex, columnIndex);
                    break;
                case solverType::GPU:
                    return solver->getMatrixElementValue<GPUSolver>(rowIndex, columnIndex);
                    break;
                default:
                    return 0.;
            }
        #else
            return solver->getMatrixElementValue<CPUSolver>(rowIndex, columnIndex);
        #endif

    }

} // end namespace
