#include "commonConstants.h"
#include "crop.h"
#include "utilities.h"
#include "basicMath.h"
#include "landUnit.h"
#include "cropDbTools.h"

#include <QString>
#include <QtSql>


bool openDbCrop(QSqlDatabase &dbCrop, const QString &dbName, QString &errorStr)
{
    // SQLite creates an empty db if the file does not exist
    if (! QFileInfo::exists(dbName) || ! QFileInfo(dbName).isFile())
    {
        errorStr = "Missing crop database: " + dbName;
        return false;
    }

    dbCrop = QSqlDatabase::addDatabase("QSQLITE", QUuid::createUuid().toString());
    dbCrop.setDatabaseName(dbName);

    if (! dbCrop.open())
    {
       errorStr = "Connection with crop database fail: " + dbName + "\n" + dbCrop.lastError().text();
       return false;
    }

    return true;
}


bool loadCropParameters(const QSqlDatabase &dbCrop, const QString &idCrop, Crit3DCrop &myCrop, QString& errorStr)
{
    myCrop.clear();

    QSqlQuery query(dbCrop);
    if (! query.prepare("SELECT * FROM crop WHERE id_crop = :idCrop"))
    {
        errorStr = "Error in reading crop parameters of " + idCrop + "\n" + query.lastError().text();
        return false;
    }

    query.bindValue(":idCrop", idCrop);

    if (! query.exec())
    {
        errorStr = "Error in reading crop parameters of " + idCrop + "\n" + query.lastError().text();
        return false;
    }

    if (! query.next())
    {
        errorStr = "Missing crop: " + idCrop;
        return false;
    }

    // NULL or invalid values are read as NODATA (getValue), never as 0
    auto readDouble = [&query](const char* field, double defaultValue = NODATA)
    {
        double value;
        if (! getValue(query.value(field), &value))
            value = defaultValue;
        return value;
    };

    auto readInt = [&query](const char* field, int defaultValue = NODATA)
    {
        int value;
        if (! getValue(query.value(field), &value))
            value = defaultValue;
        return value;
    };

    bool isTypeOk;
    const QString typeStr = query.value("type").toString();

    myCrop.idCrop = idCrop.toStdString();
    myCrop.name = query.value("crop_name").toString().toStdString();
    myCrop.type = getCropType(typeStr.toStdString(), isTypeOk);
    if (! isTypeOk)
    {
        errorStr = "Wrong crop type: '" + typeStr + "' for crop " + idCrop;
        return false;
    }

    myCrop.plantCycle = readInt("plant_cycle_max_duration");
    myCrop.sowingDoy = readInt("sowing_doy");

    // LAI
    myCrop.LAImax = readDouble("lai_max");
    myCrop.LAImin = readDouble("lai_min");
    myCrop.LAIcurve_a = readDouble("lai_curve_factor_a");
    myCrop.LAIcurve_b = readDouble("lai_curve_factor_b");

    // THERMAL THRESHOLDS
    myCrop.thermalThreshold = readDouble("thermal_threshold");
    // missing upper threshold: no cut-off (see getDailyDegreeIncrease)
    myCrop.upperThermalThreshold = readDouble("upper_thermal_threshold");
    myCrop.degreeDaysIncrease = readDouble("degree_days_lai_increase");
    myCrop.degreeDaysDecrease = readDouble("degree_days_lai_decrease");
    // default: emergence at sowing
    myCrop.degreeDaysEmergence = readDouble("degree_days_emergence");

    // ROOT
    myCrop.roots.rootShape = root::getRootDistributionType(readInt("root_shape"));
    // default: 1
    myCrop.roots.shapeDeformation = readDouble("root_shape_deformation", 1);
    myCrop.roots.rootDepthMin = readDouble("root_depth_zero");
    myCrop.roots.rootDepthMax = readDouble("root_depth_max");

    if (fieldExists(query, "roots_additional_cohesion"))
    {
        myCrop.roots.rootsAdditionalCohesion = readDouble("roots_additional_cohesion", 0);
    }
    else
    {
        // default: no mechanical effect of roots
        myCrop.roots.rootsAdditionalCohesion = 0;
    }

    myCrop.roots.degreeDaysRootGrowth = readInt("degree_days_root_increase");
    if (myCrop.roots.degreeDaysRootGrowth == NODATA && ! isEqual(myCrop.degreeDaysIncrease, NODATA))
    {
        myCrop.roots.degreeDaysRootGrowth = int(std::round(myCrop.degreeDaysIncrease));
    }

    // WATER NEEDS
    myCrop.kcMax = readDouble("kc_max");
    myCrop.psiLeaf = readInt("psi_leaf", 16000);                // [cm]
    myCrop.stressTolerance = readDouble("stress_tolerance", 0);
    myCrop.fRAW = readDouble("raw_fraction", 0.6);              // fraction of Readily Available Water

    // IRRIGATION
    getValue(query.value("irrigation_shift"), &(myCrop.irrigationShift));
    getValue(query.value("degree_days_start_irrigation"), &(myCrop.degreeDaysStartIrrigation));
    getValue(query.value("degree_days_end_irrigation"), &(myCrop.degreeDaysEndIrrigation));
    getValue(query.value("doy_start_irrigation"), &(myCrop.doyStartIrrigation));
    getValue(query.value("doy_end_irrigation"), &(myCrop.doyEndIrrigation));

    // irrigation volume [mm day-1] default: no irrigation
    myCrop.irrigationVolume = readDouble("irrigation_volume", 0);

    // LAI grass
    myCrop.LAIgrass = readDouble("lai_grass", 0);

    // max surface puddle [mm] default: 5 mm
    myCrop.maxSurfacePuddle = readDouble("max_height_surface_puddle", 5);

    // check
    std::string checkError;
    if (! myCrop.checkParameters(checkError))
    {
        errorStr = "Wrong parameters for crop " + idCrop + ": " + QString::fromStdString(checkError);
        return false;
    }

    return true;
}


bool deleteCropData(QSqlDatabase &dbCrop, const QString &cropName, QString& errorStr)
{
    QSqlQuery qry(dbCrop);
    if (cropName.isEmpty())
    {
        errorStr = "crop_name missing";
        return false;
    }

    // delete all row from table crop with crop_name
    qry.prepare( "DELETE FROM crop WHERE crop_name = :crop_name");
    qry.bindValue(":crop_name", cropName);

    if( !qry.exec() )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    return true;
}


// SQL NULL (an empty string would be stored as TEXT '')
static const QVariant NULL_VALUE = QVariant();


bool updateCropLAIparam(QSqlDatabase &dbCrop, const Crit3DCrop &myCrop, QString &errorStr)
{
    QSqlQuery qry(dbCrop);
    qry.prepare( "UPDATE crop SET sowing_doy = :sowing_doy, plant_cycle_max_duration = :max_cycle, lai_min = :lai_min, lai_max = :lai_max, lai_grass = :lai_grass, "
                 "thermal_threshold = :thermal_threshold, upper_thermal_threshold = :upper_thermal_threshold, degree_days_emergence = :degree_days_emergence, "
                 "degree_days_lai_increase = :degree_days_lai_increase, degree_days_lai_decrease = :degree_days_lai_decrease, "
                 "lai_curve_factor_a = :lai_curve_factor_a, lai_curve_factor_b = :lai_curve_factor_b, "
                 "kc_max = :kc_max WHERE id_crop = :id_crop");

    if (myCrop.isBareSoil())
    {
        qry.bindValue(":sowing_doy", NULL_VALUE);
        qry.bindValue(":max_cycle", NULL_VALUE);
        qry.bindValue(":lai_grass", NULL_VALUE);
        qry.bindValue(":degree_days_emergence", NULL_VALUE);
        qry.bindValue(":lai_min", NULL_VALUE);
        qry.bindValue(":lai_max", NULL_VALUE);
        qry.bindValue(":thermal_threshold", NULL_VALUE);
        qry.bindValue(":upper_thermal_threshold", NULL_VALUE);
        qry.bindValue(":degree_days_lai_increase", NULL_VALUE);
        qry.bindValue(":degree_days_lai_decrease", NULL_VALUE);
        qry.bindValue(":lai_curve_factor_a", NULL_VALUE);
        qry.bindValue(":lai_curve_factor_b", NULL_VALUE);
        qry.bindValue(":kc_max", NULL_VALUE);
    }
    else
    {
        if (myCrop.sowingDoy != NODATA)
        {
            qry.bindValue(":sowing_doy", myCrop.sowingDoy);
            qry.bindValue(":max_cycle", myCrop.plantCycle);
        }
        else
        {
            qry.bindValue(":sowing_doy", NULL_VALUE);
            qry.bindValue(":max_cycle", 365);
        }

        if (! isEqual(myCrop.LAIgrass, NODATA))
        {
            qry.bindValue(":lai_grass", myCrop.LAIgrass);
        }
        else
        {
            qry.bindValue(":lai_grass", NULL_VALUE);
        }

        if (myCrop.degreeDaysEmergence != 0 && ! isEqual(myCrop.degreeDaysEmergence, NODATA))
        {
            qry.bindValue(":degree_days_emergence", myCrop.degreeDaysEmergence);
        }
        else
        {
            qry.bindValue(":degree_days_emergence", NULL_VALUE);
        }

        qry.bindValue(":lai_min", myCrop.LAImin);
        qry.bindValue(":lai_max", myCrop.LAImax);

        qry.bindValue(":thermal_threshold", myCrop.thermalThreshold);
        if (! isEqual(myCrop.upperThermalThreshold, NODATA))
            qry.bindValue(":upper_thermal_threshold", myCrop.upperThermalThreshold);
        else
            qry.bindValue(":upper_thermal_threshold", NULL_VALUE);

        qry.bindValue(":degree_days_lai_increase", myCrop.degreeDaysIncrease);

        if (!isEqual(myCrop.degreeDaysDecrease, NODATA))
            qry.bindValue(":degree_days_lai_decrease", myCrop.degreeDaysDecrease);
        else
            qry.bindValue(":degree_days_lai_decrease", NULL_VALUE);

        qry.bindValue(":lai_curve_factor_a", myCrop.LAIcurve_a);
        qry.bindValue(":lai_curve_factor_b", myCrop.LAIcurve_b);
        qry.bindValue(":kc_max", myCrop.kcMax);
    }

    qry.bindValue(":id_crop", QString::fromStdString(myCrop.idCrop));

    if( ! qry.exec() )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    return true;
}


bool updateCropRootparam(QSqlDatabase &dbCrop, const Crit3DCrop &myCrop, QString &errorStr)
{
    QSqlQuery qry(dbCrop);

    qry.prepare( "UPDATE crop SET root_shape = :root_shape,"
                 " root_depth_zero = :root_depth_zero,"
                 " root_depth_max = :root_depth_max,"
                 " root_shape_deformation = :root_shape_deformation,"
                 " degree_days_root_increase = :degree_days_root_increase"
                 " WHERE id_crop = :id_crop");

    if (myCrop.isBareSoil())
    {
        qry.bindValue(":root_shape", NULL_VALUE);
        qry.bindValue(":root_depth_zero", NULL_VALUE);
        qry.bindValue(":root_depth_max", NULL_VALUE);
        qry.bindValue(":root_shape_deformation", NULL_VALUE);
        qry.bindValue(":degree_days_root_increase", NULL_VALUE);
    }
    else
    {
        qry.bindValue(":root_shape", root::getRootDistributionNumber(myCrop.roots.rootShape));
        qry.bindValue(":root_depth_zero", myCrop.roots.rootDepthMin);
        qry.bindValue(":root_depth_max", myCrop.roots.rootDepthMax);
        qry.bindValue(":root_shape_deformation", myCrop.roots.shapeDeformation);

        if (myCrop.roots.degreeDaysRootGrowth != int(NODATA))
        {
            qry.bindValue(":degree_days_root_increase", myCrop.roots.degreeDaysRootGrowth);
        }
        else
        {
            qry.bindValue(":degree_days_root_increase", NULL_VALUE);
        }
    }

    qry.bindValue(":id_crop", QString::fromStdString(myCrop.idCrop));

    if( !qry.exec() )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool updateCropIrrigationparam(QSqlDatabase &dbCrop, const Crit3DCrop &myCrop, QString &errorStr)
{
    QSqlQuery qry(dbCrop);

    qry.prepare( "UPDATE crop SET irrigation_shift = :irrigation_shift, irrigation_volume = :irrigation_volume, "
                 "degree_days_start_irrigation = :degree_days_start_irrigation, degree_days_end_irrigation = :degree_days_end_irrigation, "
                 "psi_leaf = :psi_leaf, raw_fraction = :raw_fraction, stress_tolerance = :stress_tolerance"
                 " WHERE id_crop = :id_crop");

    if (myCrop.irrigationVolume <= 0 || isEqual(myCrop.irrigationVolume, NODATA) || myCrop.isBareSoil())
    {
        qry.bindValue(":irrigation_volume", 0);
        qry.bindValue(":irrigation_shift", NULL_VALUE);
        qry.bindValue(":degree_days_start_irrigation", NULL_VALUE);
        qry.bindValue(":degree_days_end_irrigation", NULL_VALUE);
    }
    else
    {
        qry.bindValue(":irrigation_volume", myCrop.irrigationVolume);

        if (myCrop.irrigationShift != NODATA)
            qry.bindValue(":irrigation_shift", myCrop.irrigationShift);
        else
            qry.bindValue(":irrigation_shift", NULL_VALUE);

        if (myCrop.degreeDaysStartIrrigation != NODATA)
            qry.bindValue(":degree_days_start_irrigation", myCrop.degreeDaysStartIrrigation);
        else
            qry.bindValue(":degree_days_start_irrigation", NULL_VALUE);

        if (myCrop.degreeDaysEndIrrigation != NODATA)
            qry.bindValue(":degree_days_end_irrigation", myCrop.degreeDaysEndIrrigation);
        else
            qry.bindValue(":degree_days_end_irrigation", NULL_VALUE);
    }

    if (myCrop.isBareSoil() )
    {
        qry.bindValue(":psi_leaf", NULL_VALUE);
        qry.bindValue(":raw_fraction", NULL_VALUE);
        qry.bindValue(":stress_tolerance", NULL_VALUE);
    }
    else
    {
        qry.bindValue(":psi_leaf", myCrop.psiLeaf);
        qry.bindValue(":raw_fraction", myCrop.fRAW);
        qry.bindValue(":stress_tolerance", myCrop.stressTolerance);
    }

    qry.bindValue(":id_crop", QString::fromStdString(myCrop.idCrop));

    if( !qry.exec() )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool loadLandUnitList(const QSqlDatabase &dbCrop, std::vector<Crit3DLandUnit> &landUnitList, QString &errorStr)
{
    landUnitList.clear();
    errorStr.clear();

    QSqlQuery query(dbCrop);
    query.setForwardOnly(true);

    if (! query.exec("SELECT * FROM land_units"))
    {
        errorStr = query.lastError().text();
        return false;
    }

    while (query.next())
    {
        Crit3DLandUnit unit;
        unit.id = query.value("id_unit").toInt();
        unit.name = query.value("name").toString().toStdString();
        unit.description = query.value("description").toString().toStdString();
        unit.idCrop = query.value("id_crop").toString().toStdString();
        unit.idLandUse = query.value("id_landuse").toString().toUpper().toStdString();

        auto search = MapLandUseFromString.find(unit.idLandUse);
        if (search != MapLandUseFromString.end())
        {
            unit.landUseType = search->second;
        }
        else
        {
            if (! errorStr.isEmpty())
                errorStr += "\n";

            errorStr += QString("%1 is not a valid landUse type (unit %2): FALLOW is used")
                            .arg(QString::fromStdString(unit.idLandUse)).arg(unit.id);

            unit.landUseType = LANDUSE_FALLOW;
        }

        double value;
        if (getValue(query.value("roughness"), &value) && value > 0.0)
            unit.roughness = value;

        if (getValue(query.value("pond"), &value) && value >= 0.0)
            unit.pond = value;

        landUnitList.push_back(std::move(unit));
    }

    if (landUnitList.empty())
    {
        errorStr = "the table land_units is empty";
        return false;
    }

    return true;
}

