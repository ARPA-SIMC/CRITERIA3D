#ifndef CROPDBTOOLS_H
#define CROPDBTOOLS_H

    #include <vector>
    #include <QString>
    #include <QSqlDatabase>

    class Crit3DCrop;
    class Crit3DLandUnit;

    bool openDbCrop(QSqlDatabase& dbCrop, const QString& dbName, QString& errorStr);

    bool deleteCropData(QSqlDatabase &dbCrop, const QString& cropName, QString& errorStr);

    bool loadCropParameters(const QSqlDatabase &dbCrop, const QString& idCrop, Crit3DCrop &myCrop, QString& errorStr);

    bool updateCropLAIparam(QSqlDatabase &dbCrop, const Crit3DCrop &myCrop, QString &errorStr);

    bool updateCropRootparam(QSqlDatabase &dbCrop, const Crit3DCrop &myCrop, QString &errorStr);

    bool updateCropIrrigationparam(QSqlDatabase &dbCrop, const Crit3DCrop &myCrop, QString &errorStr);

    bool loadLandUnitList(const QSqlDatabase &dbCrop, std::vector<Crit3DLandUnit> &landUnitList, QString &errorStr);


#endif // CROPDBTOOLS_H
