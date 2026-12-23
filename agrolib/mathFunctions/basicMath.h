#ifndef BASICMATH_H
#define BASICMATH_H

    #ifndef COMMONCONSTANTS_H
        #include "commonConstants.h"
    #endif

    #include <vector>
    #include <cmath>
    #include <string>

    #ifndef POWER4
        #define POWER4(x) ((x) * (x) * (x) * (x))
    #endif
    #ifndef POWER3
        #define POWER3(x) ((x) * (x) * (x))
    #endif
    #ifndef POWER2
        #define POWER2(x) ((x) * (x))
    #endif
    #ifndef LOGICAL_IO
        #define LOGICAL_IO(logicCondition, val1, val2) ((logicCondition) ? (val1) : (val2))
    #endif

    inline bool isEqual(float value1, float value2)
        { return (std::fabs(static_cast<double>(value1) - static_cast<double>(value2)) < EPSILON); }

    inline bool isEqual(double value1, double value2)
        { return (std::fabs(value1 - value2) < EPSILON); }

    bool sameSignNoZero(float a, float b);
    bool sameSign(float a, float b);
    bool greaterThan(float a, float b);
    bool greaterThan(double a, double b);
    bool compareValue(float a, float b, bool isPositive);
    int integralPart(double number);
    double fractionalPart(double number);
    double inputSwitch (double x, double y1, double y2);
    double stepFunction (double x, double change, double y1, double y2);
    double boundedValue (double x, double lowerBound, double upperBound);
    void directRotation(float *point, float angle);
    void inverseRotation(float *point, float angle);
    float distance(float* x,float* y, int vectorLength);
    float distance2D(float x1,float y1, float x2, float y2);
    float norm(float* x, int vectorLength);
    bool findLinesIntersection(float q1, float m1, float q2, float m2, float* x, float* y);
    bool findLinesIntersectionAboveThreshold(float q1, float m1, float q2, float m2, float myThreshold, float* x, float* y);
    int sgn(float v);

    char* decimal_to_binary(unsigned int n, int nrBits);
    float getSinDecimalDegree(float angle);
    float getCosDecimalDegree(float angle);
    double getSinDecimalDegree(double angle);
    double getCosDecimalDegree(double angle);

    double powerIntegerExponent(double base, int exponent);

    std::string trim(const std::string& str);
    bool parseInt(const std::string& str, int& value);
    bool parseDouble(const std::string& str, double& value);
    bool parseFloat(const std::string& str, float& value);

    namespace sorting
    {
        void quicksortAscendingInteger(int *x,int first, int last);
        void quicksortDescendingInteger(int *x, int first,int last);
        void quicksortAscendingIntegerWithParameters(std::vector<int> &x, std::vector<float> &values,
                                                     int first, int last);

        float percentile(std::vector<float>& list, int& nrList, double percentage, bool sortValues);
        float percentileRank(std::vector<float> &list, float value, bool isSortValues);
        float percentileAboveThreshold(std::vector<float>& list, int& nrList, float percentage,
                                       float threshold, bool isSortValues);

        float mode(std::vector<float> &list, int* nrList, bool isSortValues);
    }


#endif // BASICMATH_H
