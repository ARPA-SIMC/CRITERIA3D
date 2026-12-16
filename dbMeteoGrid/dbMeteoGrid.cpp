#include "dbMeteoGrid.h"
#include "crit3dDate.h"
#include "meteoGrid.h"
#include "basicMath.h"
#include "utilities.h"
#include "meteoPoint.h"
#include "meteo.h"
#include "commonConstants.h"

#include <iostream>
#include <QFile>
#include <QDir>
#include <QSqlQuery>
#include <QSqlError>
#include <QSqlRecord>
#include <QTextStream>
#include <QUuid>


Crit3DMeteoGridDbHandler::Crit3DMeteoGridDbHandler()
{
    _meteoGrid = new Crit3DMeteoGrid();
}

Crit3DMeteoGridDbHandler::~Crit3DMeteoGridDbHandler()
{
    closeDatabase();
    delete _meteoGrid;
}


int Crit3DMeteoGridDbHandler::getActiveCellsNr()
{
    const int nrRows = gridStructure().header().nrRows;
    const int nrCols = gridStructure().header().nrCols;
    int nrActiveCells = 0;

    for (int row = 0; row < nrRows; row++)
    {
        for (int col = 0; col < nrCols; col++)
            if (_meteoGrid->meteoPointPointer(row, col)->active)
                nrActiveCells++;
    }

    return nrActiveCells;
}


bool Crit3DMeteoGridDbHandler::parseXMLFile(const QString &xmlFileName, QDomDocument &xmlDoc, QString &errorStr)
{
    if (xmlFileName == "")
    {
        errorStr = "Missing XML file.";
        return false;
    }

    QFile myFile(xmlFileName);
    if (!myFile.open(QIODevice::ReadOnly))
    {
        errorStr = "Open XML failed:\n" + xmlFileName + "\n" + myFile.errorString();
        return false;
    }

    int myErrLine, myErrColumn;
    QString xmlErrorStr;
    if (! xmlDoc.setContent(&myFile, &xmlErrorStr, &myErrLine, &myErrColumn))
    {
       errorStr = "Parse xml failed:" + xmlFileName
                + " Row: " + QString::number(myErrLine)
                + " - Column: " + QString::number(myErrColumn)
                + "\n" + xmlErrorStr;
        myFile.close();
        return false;
    }

    myFile.close();
    return true;
}


bool Crit3DMeteoGridDbHandler::parseXMLGrid(QString xmlFileName, QString &errorStr)
{
    QDomDocument xmlDoc;

    if (! parseXMLFile(xmlFileName, xmlDoc, errorStr)) return false;

    QDomNode child;
    QDomNode secondChild;
    TXMLvar varTable;

    QDomNode ancestor = xmlDoc.documentElement().firstChild();
    QString myTag;
    QString mySecondTag;
    int nRow = 0;
    int nCol = 0;

    _tableDaily.exists = false;
    _tableHourly.exists = false;
    _tableMonthly.exists = false;

    while(! ancestor.isNull())
    {
        if (ancestor.toElement().tagName().toUpper() == "CONNECTION")
        {
            child = ancestor.firstChild();
            while(! child.isNull())
            {
                myTag = child.toElement().tagName().toUpper();
                if (myTag == "PROVIDER")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing provider";
                        return false;
                    }
                    _connection.provider = child.toElement().text();
                    // remove white spaces
                    _connection.provider = _connection.provider.simplified();
                }
                else if (myTag == "SERVER")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing server";
                        return false;
                    }
                    _connection.server = child.toElement().text();
                    // remove white spaces
                    _connection.server = _connection.server.simplified();
                }
                else if (myTag == "NAME")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing name";
                        return false;
                    }
                    _connection.name = child.toElement().text();
                    // remove white spaces
                    _connection.name = _connection.name.simplified();
                }
                else if (myTag == "USER")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing user";
                        return false;
                    }
                    _connection.user = child.toElement().text();
                    // remove white spaces
                    _connection.user = _connection.user.simplified();
                }
                else if (myTag == "PASSWORD")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing password";
                        return false;
                    }
                    _connection.password = child.toElement().text();
                    // remove white spaces
                    _connection.password = _connection.password.simplified();
                }

                child = child.nextSibling();
            }
        }
        else if (ancestor.toElement().tagName().toUpper() == "GRIDSTRUCTURE")
        {
            if (ancestor.toElement().attribute("isregular").toUpper() == "TRUE")
            {
                _gridStructure.setIsRegular(true);
            }
            else if (ancestor.toElement().attribute("isregular").toUpper() == "FALSE")
            {
                _gridStructure.setIsRegular(false);
            }
            else
            {
                errorStr = "Invalid isRegular attribute";
                return false;
            }

            if (ancestor.toElement().attribute("isutm").toUpper() == "TRUE")
            {
                _gridStructure.setIsUTM(true);
            }
            else if (ancestor.toElement().attribute("isutm").toUpper() == "FALSE")
            {
                _gridStructure.setIsUTM(false);
            }
            else
            {
                errorStr = "Invalid isutm attribute";
                return false;
            }

            if (ancestor.toElement().attribute("istin").toUpper() == "TRUE")
            {
                _gridStructure.setIsTIN(true);
            }
            else if (ancestor.toElement().attribute("istin").toUpper() == "FALSE")
            {
                _gridStructure.setIsTIN(false);
            }
            else
            {
                errorStr = "Invalid istin attribute";
                return false;
            }

            if (ancestor.toElement().attribute("isfixedfields").toUpper() == "TRUE")
            {
                _gridStructure.setIsFixedFields(true);
                initMapMySqlVarType();
            }
            else if (ancestor.toElement().attribute("isfixedfields").toUpper() == "FALSE")
            {
                _gridStructure.setIsFixedFields(false);
            }
            else
            {
                errorStr = "Invalid isfixedfields attribute";
                return false;
            }

            if (ancestor.toElement().attribute("isensemble").toUpper() == "TRUE")
            {
                _gridStructure.setIsEnsemble(true);
            }
            else
            {
                _gridStructure.setIsEnsemble(false);
            }

            int nrmembers = ancestor.toElement().attribute("nrmembers").toInt();
            if (nrmembers!=0)
            {
                _gridStructure.setNrMembers(nrmembers);
            }
            else
            {
                _gridStructure.setNrMembers(1);
            }

            child = ancestor.firstChild();
            gis::Crit3DLatLonHeader header;
            /* init */
            header.llCorner.longitude = NODATA;
            header.llCorner.latitude = NODATA;
            header.nrRows = NODATA;
            header.nrCols = NODATA;
            header.dx = NODATA;
            header.dy = NODATA;

            while( !child.isNull())
            {
                myTag = child.toElement().tagName().toUpper();
                if (myTag == "XLL")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing XLL";
                        return false;
                    }
                    header.llCorner.longitude = child.toElement().text().toFloat();
                }
                if (myTag == "YLL")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing YLL";
                        return false;
                    }
                    header.llCorner.latitude = child.toElement().text().toFloat();
                }
                if (myTag == "NROWS")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing NROWS";
                        return false;
                    }
                    header.nrRows = child.toElement().text().toInt();
                    nRow = header.nrRows;
                }
                if (myTag == "NCOLS")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing NCOLS";
                        return false;
                    }
                    header.nrCols = child.toElement().text().toInt();
                    nCol = header.nrCols;
                }
                if (myTag == "XWIDTH")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing XWIDTH";
                        return false;
                    }
                    header.dx = child.toElement().text().toFloat();
                }
                if (myTag == "YWIDTH")
                {
                    if (child.toElement().text().isEmpty())
                    {
                        errorStr = "Missing YWIDTH";
                        return false;
                    }
                    header.dy = child.toElement().text().toFloat();
                }
                child = child.nextSibling();
            }
            _gridStructure.setHeader(header);
        }

        else if (ancestor.toElement().tagName().toUpper() == "TABLEDAILY")
        {
            _tableDaily.exists = true;

            child = ancestor.firstChild();
            while( !child.isNull())
            {
                myTag = child.toElement().tagName().toUpper();
                if (myTag == "FIELDTIME")
                {
                    _tableDaily.fieldTime = child.toElement().text();
                    // remove white spaces
                    _tableDaily.fieldTime = _tableDaily.fieldTime.simplified();
                }
                if (myTag == "PREFIX")
                {
                    _tableDaily.prefix = child.toElement().text();
                    // remove white spaces
                    _tableDaily.prefix = _tableDaily.prefix.simplified();
                }
                if (myTag == "POSTFIX")
                {
                    _tableDaily.postFix = child.toElement().text();
                    // remove white spaces
                    _tableDaily.postFix = _tableDaily.postFix.simplified();
                }
                if (myTag == "VARCODE")
                {
                    secondChild = child.firstChild();
                    _tableDaily.varcode.push_back(varTable);

                    while( !secondChild.isNull())
                    {
                        mySecondTag = secondChild.toElement().tagName().toUpper();

                        if (mySecondTag == "VARFIELD")
                        {
                            _tableDaily.varcode[_tableDaily.varcode.size()-1].varField = secondChild.toElement().text();
                        }

                        else if (mySecondTag == "VARCODE")
                        {
                            _tableDaily.varcode[_tableDaily.varcode.size()-1].varCode = secondChild.toElement().text().toInt();
                        }

                        else if (mySecondTag == "VARPRAGANAME")
                        {
                            _tableDaily.varcode[_tableDaily.varcode.size()-1].varPragaName = secondChild.toElement().text();
                            // remove white spaces
                            _tableDaily.varcode[_tableDaily.varcode.size()-1].varPragaName = _tableDaily.varcode[_tableDaily.varcode.size()-1].varPragaName.simplified();
                        }
                        else
                        {
                            _tableDaily.varcode[_tableDaily.varcode.size()-1].varCode = NODATA;
                        }

                        secondChild = secondChild.nextSibling();
                    }
                }
                child = child.nextSibling();
            }
        }

        else if (ancestor.toElement().tagName().toUpper() == "TABLEHOURLY")
        {
            _tableHourly.exists = true;

            child = ancestor.firstChild();
            while( !child.isNull())
            {
                myTag = child.toElement().tagName().toUpper();
                if (myTag == "FIELDTIME")
                {
                    _tableHourly.fieldTime = child.toElement().text();
                    // remove white spaces
                    _tableHourly.fieldTime = _tableHourly.fieldTime.simplified();
                }
                if (myTag == "PREFIX")
                {
                    _tableHourly.prefix = child.toElement().text();
                    // remove white spaces
                    _tableHourly.prefix = _tableHourly.prefix.simplified();
                }
                if (myTag == "POSTFIX")
                {
                    _tableHourly.postFix = child.toElement().text();
                    // remove white spaces
                    _tableHourly.postFix = _tableHourly.postFix.simplified();
                }
                if (myTag == "VARCODE")
                {
                    secondChild = child.firstChild();
                    _tableHourly.varcode.push_back(varTable);

                    while( !secondChild.isNull())
                    {
                        mySecondTag = secondChild.toElement().tagName().toUpper();

                        if (mySecondTag == "VARFIELD")
                        {
                            _tableHourly.varcode[_tableHourly.varcode.size()-1].varField = secondChild.toElement().text();
                        }

                        else if (mySecondTag == "VARCODE")
                        {
                            _tableHourly.varcode[_tableHourly.varcode.size()-1].varCode = secondChild.toElement().text().toInt();
                        }

                        else if (mySecondTag == "VARPRAGANAME")
                        {
                            _tableHourly.varcode[_tableHourly.varcode.size()-1].varPragaName = secondChild.toElement().text();
                            // remove white spaces
                            _tableHourly.varcode[_tableHourly.varcode.size()-1].varPragaName = _tableHourly.varcode[_tableHourly.varcode.size()-1].varPragaName.simplified();
                        }
                        else
                        {
                            _tableHourly.varcode[_tableHourly.varcode.size()-1].varCode = NODATA;
                        }

                        secondChild = secondChild.nextSibling();
                    }
                }

                child = child.nextSibling();
            }

        }
        else if (ancestor.toElement().tagName().toUpper() == "TABLEMONTHLY")
        {
            _tableMonthly.exists = true;

            child = ancestor.firstChild();
            while( !child.isNull())
            {
                myTag = child.toElement().tagName().toUpper();
                if (myTag == "VARCODE")
                {
                    secondChild = child.firstChild();
                    _tableMonthly.varcode.push_back(varTable);

                    while( !secondChild.isNull())
                    {
                        mySecondTag = secondChild.toElement().tagName().toUpper();

                        if (mySecondTag == "VARFIELD")
                        {
                            _tableMonthly.varcode[_tableMonthly.varcode.size()-1].varField = secondChild.toElement().text();
                        }

                        else if (mySecondTag == "VARCODE")
                        {
                            _tableMonthly.varcode[_tableMonthly.varcode.size()-1].varCode = secondChild.toElement().text().toInt();
                        }

                        else if (mySecondTag == "VARPRAGANAME")
                        {
                            _tableMonthly.varcode[_tableMonthly.varcode.size()-1].varPragaName = secondChild.toElement().text();
                            // remove white spaces
                            _tableMonthly.varcode[_tableMonthly.varcode.size()-1].varPragaName = _tableMonthly.varcode[_tableMonthly.varcode.size()-1].varPragaName.simplified();
                        }
                        else
                        {
                            _tableMonthly.varcode[_tableMonthly.varcode.size()-1].varCode = NODATA;
                        }

                        secondChild = secondChild.nextSibling();
                    }
                }
                child = child.nextSibling();
            }
        }

        ancestor = ancestor.nextSibling();
    }
    xmlDoc.clear();

    if (! checkXML(errorStr))
    {
        return false;
    }

    // create variable maps
    for (unsigned int i=0; i < _tableDaily.varcode.size(); i++)
    {
        try
        {
            meteoVariable gridMeteoKey = MapDailyMeteoVar.at(_tableDaily.varcode[i].varPragaName.toStdString());
            _gridDailyVar.insert(gridMeteoKey, _tableDaily.varcode[i].varCode);
        }
        catch (const std::out_of_range& oor)
        {
            QString errMess = QString("%1 does not exist" ).arg(_tableDaily.varcode[i].varPragaName);
            errorStr = oor.what() + errMess;
        }
    }

    for (unsigned int i=0; i < _tableHourly.varcode.size(); i++)
    {
        try
        {
            meteoVariable gridMeteoKey = MapHourlyMeteoVar.at(_tableHourly.varcode[i].varPragaName.toStdString());
            _gridHourlyVar.insert(gridMeteoKey, _tableHourly.varcode[i].varCode);
        }
        catch (const std::out_of_range& oor)
        {
            QString errMess = QString("%1 does not exist" ).arg(_tableHourly.varcode[i].varPragaName);
            errorStr = oor.what() + errMess;
        }
    }

    for (unsigned int i=0; i < _tableMonthly.varcode.size(); i++)
    {
        try
        {
            meteoVariable gridMeteoKey = MapMonthlyMeteoVar.at(_tableMonthly.varcode[i].varPragaName.toStdString());
            _gridMonthlyVar.insert(gridMeteoKey, _tableMonthly.varcode[i].varCode);
        }
        catch (const std::out_of_range& oor)
        {
            QString errMess = QString("%1 does not exist" ).arg(_tableMonthly.varcode[i].varPragaName);
            errorStr = oor.what() + errMess;
        }
    }

    _meteoGrid->setGridStructure(_gridStructure);
    _meteoGrid->initMeteoPoints(nRow, nCol);

    return true;
}


void Crit3DMeteoGridDbHandler::initMapMySqlVarType()
{
    _mapDailyMySqlVarType[dailyAirTemperatureMin] = "float(4,1)";
    _mapDailyMySqlVarType[dailyAirTemperatureMax] = "float(4,1)";
    _mapDailyMySqlVarType[dailyAirTemperatureAvg] = "float(4,1)";
    _mapDailyMySqlVarType[dailyPrecipitation] = "float(4,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyAirRelHumidityMin] = "tinyint(3) UNSIGNED";
    _mapDailyMySqlVarType[dailyAirRelHumidityMax] = "tinyint(3) UNSIGNED";
    _mapDailyMySqlVarType[dailyAirRelHumidityAvg] = "tinyint(3) UNSIGNED";
    _mapDailyMySqlVarType[dailyGlobalRadiation] = "float(5,2) UNSIGNED";
    _mapDailyMySqlVarType[dailyWindScalarIntensityAvg] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyWindScalarIntensityMax] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyWindVectorIntensityAvg] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyWindVectorIntensityMax] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyWindVectorDirectionPrevailing] = "smallint(3) UNSIGNED";
    _mapDailyMySqlVarType[dailyReferenceEvapotranspirationHS] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyReferenceEvapotranspirationPM] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyHeatingDegreeDays] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyCoolingDegreeDays] = "float(3,1) UNSIGNED";
    _mapDailyMySqlVarType[dailyLeafWetness] = "tinyint(3) UNSIGNED";
    _mapDailyMySqlVarType[dailyWaterTableDepth] = "tinyint(3) UNSIGNED";

    _mapHourlyMySqlVarType[airTemperature] = "float(4,1)";
    _mapHourlyMySqlVarType[precipitation] = "float(4,1) UNSIGNED";
    _mapHourlyMySqlVarType[airRelHumidity] = "tinyint(3) UNSIGNED";
    _mapHourlyMySqlVarType[globalIrradiance] = "float(5,1) UNSIGNED";
    _mapHourlyMySqlVarType[netIrradiance] = "float(5,1) UNSIGNED";
    _mapHourlyMySqlVarType[windScalarIntensity] = "float(3,1) UNSIGNED";
    _mapHourlyMySqlVarType[windVectorIntensity] = "float(3,1) UNSIGNED";
    _mapHourlyMySqlVarType[windVectorDirection] = "smallint(3) UNSIGNED";
    _mapHourlyMySqlVarType[referenceEvapotranspiration] = "float(3,1) UNSIGNED";
    _mapHourlyMySqlVarType[leafWetness] = "tinyint(3) UNSIGNED";
}


bool Crit3DMeteoGridDbHandler::checkXML(QString &errorStr)
{
    /* connection */
    if (_connection.provider.isNull() || _connection.provider.isEmpty())
    {
        errorStr = "Missing connection provider";
        return false;
    }
    if (_connection.server.isNull() || _connection.server.isEmpty())
    {
        errorStr = "Missing connection server";
        return false;
    }
    if (_connection.name.isNull() || _connection.name.isEmpty())
    {
        errorStr = "Missing connection name";
        return false;
    }
    if (_connection.user.isNull() || _connection.user.isEmpty())
    {
        errorStr = "Missing connection user";
        return false;
    }
    if (_connection.password.isNull() || _connection.password.isEmpty())
    {
        errorStr = "Missing connection password";
        return false;
    }

    /* grid structure */

    if (_gridStructure.header().llCorner.longitude == NODATA)
    {
        errorStr = "Error missing xll tag";
        return false;
    }
    if (_gridStructure.header().llCorner.latitude == NODATA)
    {
        errorStr = "Error missing yll tag";
        return false;
    }
    if (_gridStructure.header().nrRows == NODATA)
    {
        errorStr = "Error missing nrows tag";
        return false;
    }
    if (_gridStructure.header().nrCols == NODATA)
    {
        errorStr = "Error missing ncols tag";
        return false;
    }
    if (_gridStructure.header().dx == NODATA)
    {
        errorStr = "Error missing xwidth tag";
        return false;
    }
    if (_gridStructure.header().dy == NODATA)
    {
        errorStr = "Error missing ywidth tag";
        return false;
    }

    if (_gridStructure.isUTM() == true && _gridStructure.header().dx != _gridStructure.header().dy )
    {
        errorStr = "UTM grid with dx != dy";
        return false;
    }

    /* table daily */
    if (_tableDaily.exists)
    {
        if (_tableDaily.fieldTime.isNull() || _tableDaily.fieldTime.isEmpty())
        {
            errorStr = "Missing table Daily fieldTime";
            return false;
        }

        if (_tableDaily.varcode.size() < 1 && _tableHourly.varcode.size() < 1)
        {
            errorStr = "Missing daily and hourly var code";
            return false;
        }

        for (unsigned int i=0; i < _tableDaily.varcode.size(); i++)
        {
            if (_tableDaily.varcode[i].varCode == NODATA)
            {
                errorStr = "Missing daily var code";
                return false;
            }
            if (_tableDaily.varcode[i].varPragaName.isNull() || _tableDaily.varcode[i].varPragaName.isEmpty())
            {
                errorStr = "Missing daily varPragaName";
                return false;
            }
            if (_gridStructure.isFixedFields() == true && (_tableDaily.varcode[i].varField.isNull() || _tableDaily.varcode[i].varField.isEmpty()) )
            {
                errorStr = "Fixed Field: Missing daily varField";
                return false;
            }
        }
    }

    /* table hourly */
    if (_tableHourly.exists)
    {
        if (_tableHourly.fieldTime.isNull() || _tableHourly.fieldTime.isEmpty())
        {
            errorStr = "Missing table Hourly fieldTime";
            return false;
        }

        for (unsigned int i=0; i < _tableHourly.varcode.size(); i++)
        {
            if (_tableHourly.varcode[i].varCode == NODATA)
            {
                errorStr = "Missing hourly var code";
                return false;
            }
            if (_tableHourly.varcode[i].varPragaName.isNull() || _tableHourly.varcode[i].varPragaName.isEmpty())
            {
                errorStr = "Missing hourly varPragaName";
                return false;
            }
            if (_gridStructure.isFixedFields() == true && (_tableHourly.varcode[i].varField.isNull() || _tableHourly.varcode[i].varField.isEmpty()) )
            {
                errorStr = "Fixed Field: Missing hourly varField";
                return false;
            }
        }
    }

    /* table monthly */
    if (_tableMonthly.exists)
    {
        for (unsigned int i=0; i < _tableMonthly.varcode.size(); i++)
        {
            if (_tableMonthly.varcode[i].varCode == NODATA)
            {
                errorStr = "Missing monthly var code";
                return false;
            }
            if (_tableMonthly.varcode[i].varPragaName.isNull() || _tableMonthly.varcode[i].varPragaName.isEmpty())
            {
                errorStr = "Missing monthly varPragaName";
                return false;
            }
        }
    }

    return true;
}


int Crit3DMeteoGridDbHandler::getDailyVarCode(meteoVariable meteoGridDailyVar)
{
    int varCode = NODATA;

    //check
    if (meteoGridDailyVar == noMeteoVar)
    {
        return varCode;
    }

    if (_gridDailyVar.empty())
    {
        //qDebug() << "_gridDailyVar is empty";
        return varCode;
    }

    if(_gridDailyVar.contains(meteoGridDailyVar))
    {
        varCode = _gridDailyVar[meteoGridDailyVar];
    }

    return varCode;
}


meteoVariable Crit3DMeteoGridDbHandler::getDailyVarEnum(int varCode)
{
    if (varCode == NODATA)
    {
        return noMeteoVar;
    }

    QMapIterator<meteoVariable, int> i(_gridDailyVar);
    while (i.hasNext()) {
        i.next();
        if (i.value() == varCode)
        {
            return i.key();
        }
    }

    return noMeteoVar;
}


int Crit3DMeteoGridDbHandler::getHourlyVarCode(meteoVariable meteoGridHourlyVar)
{
    //check
    if (meteoGridHourlyVar == noMeteoVar)
    {
        return NODATA;
    }

    if (_gridHourlyVar.empty())
    {
        return NODATA;
    }

    int varCode = NODATA;
    if(_gridHourlyVar.contains(meteoGridHourlyVar))
    {
        varCode = _gridHourlyVar[meteoGridHourlyVar];
    }

    return varCode;
}


meteoVariable Crit3DMeteoGridDbHandler::getHourlyVarEnum(int varCode)
{
    if (varCode == NODATA)
    {
        return noMeteoVar;
    }

    QMapIterator<meteoVariable, int> i(_gridHourlyVar);
    while (i.hasNext()) {
        i.next();
        if (i.value() == varCode)
        {
            return i.key();
        }
    }

    return noMeteoVar;
}


int Crit3DMeteoGridDbHandler::getMonthlyVarCode(meteoVariable meteoGridMonthlyVar)
{
    if (meteoGridMonthlyVar == noMeteoVar)
    {
        return NODATA;
    }

    if (_gridMonthlyVar.empty())
    {
        return NODATA;
    }

    if(_gridMonthlyVar.contains(meteoGridMonthlyVar))
    {
        return _gridMonthlyVar[meteoGridMonthlyVar];
    }

    return NODATA;
}


QString Crit3DMeteoGridDbHandler::getMonthlyVarField(meteoVariable meteoGridMonthlyVar)
{
    if (meteoGridMonthlyVar == noMeteoVar)
    {
        return "";
    }
    if (_gridMonthlyVar.empty())
    {
        return "";
    }
    if(_gridMonthlyVar.contains(meteoGridMonthlyVar))
    {
        return QString::number(_gridMonthlyVar[meteoGridMonthlyVar]);
    }

    return "";
}


meteoVariable Crit3DMeteoGridDbHandler::getMonthlyVarEnum(int varCode)
{
    if (varCode == NODATA)
    {
        return noMeteoVar;
    }

    QMapIterator<meteoVariable, int> i(_gridMonthlyVar);
    while (i.hasNext())
    {
        i.next();
        if (i.value() == varCode)
        {
            return i.key();
        }
    }

    return noMeteoVar;

}


std::string Crit3DMeteoGridDbHandler::getDailyPragaName(meteoVariable meteoVar)
{
    std::map<std::string, meteoVariable>::const_iterator it;
    std::string key = "";

    for (it = MapDailyMeteoVar.begin(); it != MapDailyMeteoVar.end(); ++it)
    {
        if (it->second == meteoVar)
        {
            key = it->first;
            break;
        }
    }

    return key;
}


std::string Crit3DMeteoGridDbHandler::getHourlyPragaName(meteoVariable meteoVar)
{
    std::map<std::string, meteoVariable>::const_iterator it;
    std::string key = "";

    for (it = MapHourlyMeteoVar.begin(); it != MapHourlyMeteoVar.end(); ++it)
    {
        if (it->second == meteoVar)
        {
            key = it->first;
            break;
        }
    }

    return key;
}


std::string Crit3DMeteoGridDbHandler::getMonthlyPragaName(meteoVariable meteoVar)
{
    std::map<std::string, meteoVariable>::const_iterator it;
    std::string key = "";

    for (it = MapMonthlyMeteoVar.begin(); it != MapMonthlyMeteoVar.end(); ++it)
    {
        if (it->second == meteoVar)
        {
            key = it->first;
            break;
        }
    }

    return key;
}


bool Crit3DMeteoGridDbHandler::openDatabase(QString &errorStr)
{
    if (! _db.isOpen())
    {
        if (_connection.provider.toUpper() != "MYSQL")
        {
            errorStr = "Provider not supported: " + _connection.provider;
            return false;
        }

        closeDatabase();    // libera un'eventuale connessione precedente

        _db = QSqlDatabase::addDatabase("QMYSQL", QUuid::createUuid().toString());

        _db.setHostName(_connection.server);
        _db.setDatabaseName(_connection.name);
        _db.setUserName(_connection.user);
        _db.setPassword(_connection.password);
        // _db.setPort(_connection.port);

        if (!_db.open())
        {
           errorStr = "Connection with database fail!\n" + _db.lastError().text();
           return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::openNewConnection(QSqlDatabase &myDb, const QString &connectionName, QString &errorStr)
{
    if (_connection.provider.toUpper() != "MYSQL")
    {
        errorStr = "Provider not supported: " + _connection.provider;
        return false;
    }

    myDb = QSqlDatabase::addDatabase("QMYSQL", connectionName);

    myDb.setHostName(_connection.server);
    myDb.setDatabaseName(_connection.name);
    myDb.setUserName(_connection.user);
    myDb.setPassword(_connection.password);
    // _db.setPort(_connection.port);

    if (! myDb.open())
    {
        errorStr = "Connection with database fail!\n" + myDb.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::openServerConnection(QString &errorStr)
{
    if (_connection.provider.toUpper() != "MYSQL")
    {
        errorStr = "Provider not supported: " + _connection.provider;
        return false;
    }

    closeDatabase();    // libera un'eventuale connessione precedente

    _db = QSqlDatabase::addDatabase("QMYSQL", QUuid::createUuid().toString());
    _db.setHostName(_connection.server);
    _db.setUserName(_connection.user);
    _db.setPassword(_connection.password);
    // _db.setPort(_connection.port);

    if (! _db.open())
    {
        errorStr = "Connection with server failed!\n" + _db.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::checkExistDatabase(bool &exists, QString &errorStr)
{
    exists = false;

    if (! openServerConnection(errorStr))
        return false;

    bool isOk = true;
    {
        QSqlQuery query(_db);
        query.prepare("SELECT SCHEMA_NAME FROM information_schema.SCHEMATA WHERE SCHEMA_NAME = :name");
        query.bindValue(":name", _connection.name);

        if (query.exec())
        {
            exists = query.next();
        }
        else
        {
            errorStr = "MySQL error: " + query.lastError().text();
            isOk = false;
        }
    }   // query distrutta qui, prima di closeDatabase

    closeDatabase();
    return isOk;
}


bool Crit3DMeteoGridDbHandler::deleteDatabase(QString &errorStr)
{
    if (! _db.isOpen())
    {
        errorStr = "Database connection is not open.";
        return false;
    }

    QSqlQuery query(_db);
    if (! query.exec("DROP DATABASE IF EXISTS `" + _connection.name + "`"))
    {
        errorStr = "MySQL error: " + query.lastError().text();
        return false;
    }

    return true;
}


// create new database - if it exists will be deleted
bool Crit3DMeteoGridDbHandler::newDatabase(QString &errorStr, const QString &dbName)
{
    if (! openServerConnection(errorStr))
        return false;

    {
        QSqlQuery query(_db);

        if (! query.exec("DROP DATABASE IF EXISTS `" + dbName + "`"))
        {
            errorStr = "MySQL error: " + query.lastError().text();
            closeDatabase();
            return false;
        }

        if (! query.exec("CREATE DATABASE `" + dbName + "`"))
        {
            errorStr = "MySQL error: " + query.lastError().text();
            closeDatabase();
            return false;
        }
    }

    _db.close();
    _db.setDatabaseName(dbName);
    if (! _db.open())
    {
        errorStr = "Connection with database failed!\n" + _db.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::newDatabase(QString &errorStr)
{
    return newDatabase(errorStr, _connection.name);
}


void Crit3DMeteoGridDbHandler::closeDatabase()
{
    if (_db.isValid())
    {
        QString connection = _db.connectionName();
        _db.close();
        _db = QSqlDatabase();
        _db.removeDatabase(connection);
    }
}


bool Crit3DMeteoGridDbHandler::loadCellProperties(QString &errorStr)
{
    QSqlQuery qry(_db);
    int row, col, active, height;
    QString code, name, tableCellsProp;

    std::string dataset = _connection.name.toStdString();

    qry.prepare( "SHOW TABLES LIKE '%ells%roperties'" );
    if(! qry.exec() )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        qry.next();
        tableCellsProp = qry.value(0).toString();
    }

    QString statement = QString("SELECT * FROM `%1` ORDER BY Code").arg(tableCellsProp);

    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        bool hasHeight = true;
        while (qry.next())
        {

            if (! getValue(qry.value("Code"), &code))
            {
                errorStr = "Missing data: Code";
                return false;
            }

            // facoltativa
            if (! getValue(qry.value("Name"), &name))
            {
                name = code;
            }

            if (! getValue(qry.value("Row"), &row))
            {
                errorStr = "Missing data: Row";
                return false;
            }

            if (! getValue(qry.value("Col"), &col))
            {
                errorStr = "Missing data: Col";
                return false;
            }

            // height: facoltativa
            height = NODATA;
            if (hasHeight)
            {
                if (! qry.value("Height").isValid())
                    hasHeight = false;
                else
                    getValue(qry.value("Height"), &height);
            }

            if (! getValue(qry.value("Active"), &active))
            {
                errorStr = "Missing data: Active";
                return false;
            }

            if (row >= 0 && row < _meteoGrid->gridStructure().header().nrRows
                && col >= 0 && col < _meteoGrid->gridStructure().header().nrCols)
            {
                double x, y;
                _meteoGrid->fillMeteoPoint(row, col, code.toStdString(), name.toStdString(), dataset, height, active, x, y);
            }
            else
            {
                errorStr = "Row or Col > nrRows or nrCols";
                return false;
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::newCellProperties(QString &errorStr)
{
    QSqlQuery qry(_db);
    QString table = "CellsProperties";
    QString statement = QString("CREATE TABLE `%1`"
                                "(`Code` varchar(6) NOT NULL PRIMARY KEY, `Name` varchar(50), "
                                "`Row` INT, `Col` INT, `X` DOUBLE(16,2), `Y` "
                                "DOUBLE(16,2), `Height` DOUBLE(16,2), `Active` INT)").arg(table);
    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::writeCellProperties(const Crit3DMeteoGridStructure& myStructure, QString &errorStr)
{
    QSqlQuery qry(_db);
    const QString table = "CellsProperties";

    const std::string dataset = _connection.name.toStdString();

    QString statement = QString(("INSERT INTO `%1` (`Code`, `Row`, `Col`,`X`,`Y`, `Active`) VALUES ")).arg(table);

    // standard QGis: first value at top left
    int id = 0;
    for (int col = 0; col < myStructure.nrCol(); col++)
    {
        for (int row = myStructure.nrRow() - 1; row>=0; row--)
        {
            id++;
            const QString myCode = QString("%1").arg(id, 6, 10, QChar('0'));
            double utmx, utmy;
            _meteoGrid->fillMeteoPoint(row, col, myCode.toStdString(), "", dataset, NODATA, 1, utmx, utmy);
            statement += QString(" ('%1','%2','%3','%4','%5',1),").arg(myCode).arg(row).arg(col).arg(utmx, 0, 'f', 2).arg(utmy, 0, 'f', 2);
        }
    }
    statement = statement.left(statement.length() - 1);

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::activeAllCells(QString &errorStr)
{
    QSqlQuery qry(_db);
    qry.prepare( "UPDATE CellsProperties SET Active = 1" );
    if(! qry.exec())
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::setActiveStateCellsInList(QString &errorStr, const QList<QString> &idList, bool activeState)
{
    QSqlQuery qry(_db);
    QString statement = QString("UPDATE CellsProperties SET Active = %1 WHERE `Code` IN ('%2')").arg(activeState).arg(idList.join("','"));

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        return true;
    }
}


bool Crit3DMeteoGridDbHandler::loadIdMeteoProperties(QString &errorStr, const QString &idMeteo)
{
    int row, col, active, height;
    QString code, name, tableCellsProp;

    QSqlQuery qry(_db);
    qry.prepare( "SHOW TABLES LIKE '%ells%roperties'" );
    if(! qry.exec() )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        qry.next();
        tableCellsProp = qry.value(0).toString();
    }

    std::string dataset = _connection.name.toStdString();

    QString statement = QString("SELECT * FROM `%1` WHERE `Code` = '%2'").arg(tableCellsProp, idMeteo);

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        bool hasHeight = true;
        while (qry.next())
        {

            if (! getValue(qry.value("Code"), &code))
            {
                errorStr = "Missing data: Code";
                return false;
            }

            // facoltativa
            if (! getValue(qry.value("Name"), &name))
            {
                name = code;
            }

            if (! getValue(qry.value("Row"), &row))
            {
                errorStr = "Missing data: Row";
                return false;
            }

            if (! getValue(qry.value("Col"), &col))
            {
                errorStr = "Missing data: Col";
                return false;
            }

            // height: facoltativa
            height = NODATA;
            if (hasHeight)
            {
                if (! qry.value("Height").isValid())
                    hasHeight = false;
                else
                    getValue(qry.value("Height"), &height);
            }

            if (! getValue(qry.value("Active"), &active))
            {
                errorStr = "Missing data: Active";
                return false;
            }

            if (row >= 0 && row < _meteoGrid->gridStructure().header().nrRows &&
                col >= 0 && col < _meteoGrid->gridStructure().header().nrCols)
            {
                double x, y;
                _meteoGrid->fillMeteoPoint(row, col, code.toStdString(), name.toStdString(), dataset, height, active, x, y);
            }
            else
            {
                errorStr = "wrong Row or Col";
                return false;
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::updateMeteoGridDate(QString &errorStr)
{
    QList<QString> tableList = _db.tables(QSql::Tables);
    if (tableList.size() <= 1)
    {
        errorStr = "No data.";
        return false;
    }

    QString tableNotFoundError = "1146";

    std::string id;
    int row = 0;
    int col = 0;
    if (!_meteoGrid->findFirstActiveMeteoPoint(&id, &row, &col))
    {
        errorStr = "No active cells.";
        return false;
    }

    QDate noDate = QDate(1800, 1, 1);

    _lastDailyDate = noDate;
    _firstDailyDate= noDate;
    _lastHourlyDate = noDate;
    _firstHourlyDate = noDate;
    _lastMonthlyDate = noDate;
    _firstMonthlyDate = noDate;

    QString tableD = _tableDaily.prefix + QString::fromStdString(id) + _tableDaily.postFix;

    QSqlQuery qry(_db);

    bool dailyOk = false;
    if (_tableDaily.exists)
    {
        QString statement = QString("SELECT MIN(%1) as minDate, MAX(%1) as maxDate FROM `%2`").arg(_tableDaily.fieldTime, tableD);
        if( qry.exec(statement) )
        {
            dailyOk = true;
        }
        else
        {
            while( qry.lastError().nativeErrorCode() == tableNotFoundError
                   && (col < _gridStructure.header().nrCols-1
                       || row < _gridStructure.header().nrRows-1))
            {
                if ( col < _gridStructure.header().nrCols-1)
                {
                    col++;
                }
                else if( row < _gridStructure.header().nrRows-1)
                {
                    row++;
                    col = 0;
                }

                if (_meteoGrid->findFirstActiveMeteoPoint(&id, &row, &col))
                {   
                    tableD = _tableDaily.prefix + QString::fromStdString(id) + _tableDaily.postFix;
                    statement = QString("SELECT MIN(%1) as minDate, MAX(%1) as maxDate FROM `%2`").arg(_tableDaily.fieldTime, tableD);
                    if (qry.exec(statement))
                    {
                        dailyOk = true;
                        break;
                    }
                }
                else
                    break;
            }
        }

        if (qry.lastError().type() != QSqlError::NoError
            && qry.lastError().nativeErrorCode() != tableNotFoundError)
        {
            errorStr = qry.lastError().text();
            return false;
        }

        if (dailyOk)
        {
            if (qry.next())
            {
                QDate temp;
                if (getValue(qry.value("minDate"), &temp))
                {
                    _firstDailyDate = temp;
                }

                if (getValue(qry.value("maxDate"), &temp))
                {
                    _lastDailyDate = temp;
                }
            }
            else
            {
                errorStr = "Daily time field not found: " + _tableDaily.fieldTime;
                return false;
            }
        }
    }

    bool hourlyOk = false;
    if (_tableHourly.exists)
    {
        row = 0;
        col = 0;
        _meteoGrid->findFirstActiveMeteoPoint(&id, &row, &col);
        QString tableH = _tableHourly.prefix + QString::fromStdString(id) + _tableHourly.postFix;

        QString statement = QString("SELECT MIN(%1) as minDate, MAX(%1) as maxDate FROM `%2`").arg(_tableHourly.fieldTime, tableH);

        if(qry.exec(statement))
        {
            hourlyOk = true;
        }
        else
        {
            while( qry.lastError().nativeErrorCode() == tableNotFoundError
                   && (col < _gridStructure.header().nrCols-1
                   || row < _gridStructure.header().nrRows-1))
            {
                if ( col < _gridStructure.header().nrCols-1)
                {
                    col++;
                }
                else if( row < _gridStructure.header().nrRows-1)
                {
                    row++;
                    col = 0;
                }

                if (_meteoGrid->findFirstActiveMeteoPoint(&id, &row, &col))
                {   
                    tableH = _tableHourly.prefix + QString::fromStdString(id) + _tableHourly.postFix;

                    statement = QString("SELECT MIN(%1) as minDate, MAX(%1) as maxDate FROM `%2`").arg(_tableHourly.fieldTime, tableH);
                    if (qry.exec(statement))
                    {
                        hourlyOk = true;
                        break;
                    }
                }
                else
                    break;
            }
        }

        if (qry.lastError().type() != QSqlError::NoError
            && qry.lastError().nativeErrorCode() != tableNotFoundError)
        {
            errorStr = qry.lastError().text();
            return false;
        }

        if (hourlyOk)
        {
            if (qry.next())
            {
                QDate temp;
                if (getValue(qry.value("minDate"), &temp))
                {
                    _firstHourlyDate = temp;
                }

                if (getValue(qry.value("maxDate"), &temp))
                {
                    // the last hourly day is always incomplete, there is just 00.00 value
                    _lastHourlyDate = temp.addDays(-1);
                }
            }
            else
            {
                errorStr = "Hourly time field not found: " + _tableHourly.fieldTime;
                return false;
            }
        }
    }

    if (_tableMonthly.exists)
    {
        QString tableM = "MonthlyData";
        QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                                    "(PragaYear smallint(4) UNSIGNED, PragaMonth tinyint(2) UNSIGNED, PointCode VARCHAR(6), "
                                    "VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(PragaYear,PragaMonth,PointCode,VariableCode))").arg(tableM);

        if(! qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }

        int minPragaYear = NODATA;
        int maxPragaYear = NODATA;
        int minPragaMonth = NODATA;
        int maxPragaMonth = NODATA;

        statement = QString("SELECT MIN(%1) as minYear, MAX(%1) as maxYear FROM `%2`").arg("PragaYear", tableM);
        qry.exec(statement);

        if ( qry.lastError().type() != QSqlError::NoError )
        {
            errorStr = qry.lastError().text();
            return false;
        }
        else
        {
            if (qry.next())
            {
                getValue(qry.value("minYear"), &minPragaYear);
                getValue(qry.value("maxYear"), &maxPragaYear);
            }
            else
            {
                errorStr = "PragaYear field not found";
                return false;
            }
        }
        statement = QString("SELECT MIN(%1) as minMonth FROM `%2` WHERE PragaYear=%3 ").arg("PragaMonth", tableM).arg(minPragaYear);
        qry.exec(statement);

        if ( qry.lastError().type() != QSqlError::NoError )
        {
            errorStr = qry.lastError().text();
            return false;
        }
        else
        {
            if (qry.next())
            {
                getValue(qry.value("minMonth"), &minPragaMonth);
            }
            else
            {
                errorStr = "PragaMonth field not found";
                return false;
            }
        }

        statement = QString("SELECT MAX(%1) as maxMonth FROM `%2` WHERE PragaYear=%3 ").arg("PragaMonth", tableM).arg(maxPragaYear);
        qry.exec(statement);

        if ( qry.lastError().type() != QSqlError::NoError )
        {
            errorStr = qry.lastError().text();
            return false;
        }
        else
        {
            if (qry.next())
            {
                getValue(qry.value("maxMonth"), &maxPragaMonth);
            }
            else
            {
                errorStr = "PragaMonth field not found";
                return false;
            }
        }

        if (minPragaYear != NODATA && maxPragaYear != NODATA &&
                minPragaMonth != NODATA && maxPragaMonth != NODATA) {

            _lastMonthlyDate.setDate(maxPragaYear, maxPragaMonth, getDaysInMonth(maxPragaMonth, maxPragaYear));
            _firstMonthlyDate.setDate(minPragaYear, minPragaMonth, 1);
        }
    }

    // FIRST DATE
    _firstDate = noDate;
    if (_firstDailyDate != noDate)
    {
        _firstDate = _firstDailyDate;
    }
    if (_firstHourlyDate != noDate && (_firstDate == noDate || _firstHourlyDate < _firstDate))
    {
        _firstDate = _firstHourlyDate;
    }
    if (_firstMonthlyDate != noDate && (_firstDate == noDate || _firstMonthlyDate < _firstDate))
    {
        _firstDate = _firstMonthlyDate;
    }

    // LAST DATE
    _lastDate = noDate;
    if (_lastDailyDate != noDate)
    {
        _lastDate = _lastDailyDate;
    }
    if (_lastHourlyDate != noDate && (_lastDate == noDate || _lastHourlyDate > _lastDate))
    {
        _lastDate = _lastHourlyDate;
    }
    if (_lastMonthlyDate != noDate && (_lastDate == noDate || _lastMonthlyDate > _lastDate))
    {
        _lastDate = _lastMonthlyDate;
    }

    if (_firstDate == noDate || _lastDate == noDate)
    {
        errorStr = "Missing data.";
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridDailyDataRowCol(int row, int col, QSqlDatabase &myDb, const QString &meteoPointId,
                                                       const QDate &firstDate, const QDate &lastDate, QString &errorStr)
{
    errorStr = "";
    QString tableD = _tableDaily.prefix + meteoPointId + _tableDaily.postFix;

    int numberOfDays = firstDate.daysTo(lastDate) + 1;
    _meteoGrid->meteoPointPointer(row, col)->initializeObsDataD(numberOfDays, getCrit3DDate(firstDate));

    if (_firstDailyDate.isValid() && _lastDailyDate.isValid())
    {
        if (_firstDailyDate.year() != 1800 && _lastDailyDate.year() != 1800)
        {
            if (firstDate > _lastDailyDate || lastDate < _firstDailyDate)
            {
                errorStr = "Missing data in this time interval.";
                return false;
            }
        }
    }

    QSqlQuery qry(myDb);
    QString statement;

    bool isSingleDate = false;
    if (firstDate == lastDate)
    {
        statement = QString("SELECT * FROM `%1` WHERE %2 = '%3'").arg(tableD, _tableDaily.fieldTime, firstDate.toString("yyyy-MM-dd"));
        isSingleDate = true;
    }
    else
    {
        statement = QString("SELECT * FROM `%1` WHERE %2 >= '%3' AND %2 <= '%4' ORDER BY %2")
        .arg(tableD, _tableDaily.fieldTime, firstDate.toString("yyyy-MM-dd"), lastDate.toString("yyyy-MM-dd"));
    }
    qry.prepare(statement);

    if(! qry.exec())
    {
        errorStr = qry.lastError().text();
        return false;
    }

    int idxValue = qry.record().indexOf("Value");
    int idxVariableCode = qry.record().indexOf("VariableCode");
    int idxTime = qry.record().indexOf(_tableDaily.fieldTime);
    if (idxValue < 0 || idxVariableCode < 0 || (! isSingleDate && idxTime < 0))
    {
        errorStr = "Missing one or more required fields.";
        return false;
    }

    int varCode;
    float value;
    QDate currentDate = firstDate;
    Crit3DDate myDate = getCrit3DDate(currentDate);

    while (qry.next())
    {
        getValue(qry.value(idxValue), &value);

        if (isEqual(value, NODATA))
            continue;

        if (! isSingleDate)
        {
            if (! getValue(qry.value(idxTime), &currentDate))
            {
                errorStr = "Missing " + _tableDaily.fieldTime;
                return false;
            }
            myDate = getCrit3DDate(currentDate);
        }

        if (! getValue(qry.value(idxVariableCode), &varCode))
        {
            errorStr = "Missing VariableCode";
            return false;
        }

        meteoVariable variable = getDailyVarEnum(varCode);

        if (! _meteoGrid->meteoPointPointer(row, col)->setMeteoPointValueD(myDate, variable, value))
        {
            errorStr = "Error in setMeteoPointValueD";
            return false;
        }
    }
    qry.clear();

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridDailyData(QString &errorStr, const QString &meteoPointId, const QDate &firstDate, const QDate &lastDate)
{
    unsigned row, col;
    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing meteoPoint id: " + meteoPointId;
        return false;
    }

    return loadGridDailyDataRowCol(row, col, _db, meteoPointId, firstDate, lastDate, errorStr);
}


bool Crit3DMeteoGridDbHandler::loadGridDailyMeteoPrec(QString &errorStr, const QString &meteoPointId, const QDate &firstDate, const QDate &lastDate)
{
    errorStr = "";
    QString tableD = _tableDaily.prefix + meteoPointId + _tableDaily.postFix;

    unsigned row, col;
    if ( !_meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing meteoPoint id: " + meteoPointId;
        return false;
    }

    int numberOfDays = firstDate.daysTo(lastDate) + 1;
    _meteoGrid->meteoPointPointer(row, col)->initializeObsDataD(numberOfDays, getCrit3DDate(firstDate));

    if (_firstDailyDate.isValid() && _lastDailyDate.isValid())
    {
        if (_firstDailyDate.year() != 1800 && _lastDailyDate.year() != 1800)
        {
            if (firstDate > _lastDailyDate || lastDate < _firstDailyDate)
            {
                errorStr = "Missing data in this time interval.";
                return false;
            }
        }
    }

    QSqlQuery qry(_db);
    QString statement;
    bool isSingleDate = false;
    QDate date;

    QList<QString> varList;
    varList.push_back(QString::number(getDailyVarCode(dailyAirTemperatureMin)));
    varList.push_back(QString::number(getDailyVarCode(dailyAirTemperatureMax)));
    varList.push_back(QString::number(getDailyVarCode(dailyAirTemperatureAvg)));
    varList.push_back(QString::number(getDailyVarCode(dailyPrecipitation)));


    if (firstDate == lastDate)
    {
        statement = QString("SELECT * FROM `%1` WHERE %2 = '%3' AND `VariableCode` IN ('%4')")
                        .arg(tableD, _tableDaily.fieldTime, firstDate.toString("yyyy-MM-dd"), varList.join("','"));
        isSingleDate = true;
        date = firstDate;
    }
    else
    {
        statement = QString("SELECT * FROM `%1` WHERE %2 >= '%3' AND %2 <= '%4' AND `VariableCode` IN ('%5') ORDER BY %2")
                        .arg(tableD, _tableDaily.fieldTime, firstDate.toString("yyyy-MM-dd"), lastDate.toString("yyyy-MM-dd"), varList.join("','"));
    }
    qry.prepare(statement);

    if(! qry.exec())
    {
        errorStr = qry.lastError().text();
        return false;
    }

    int varCode;
    float value;
    while (qry.next())
    {
        getValue(qry.value("Value"), &value);

        if (value != NODATA)
        {
            if (! isSingleDate)
            {
                if (! getValue(qry.value(_tableDaily.fieldTime), &date))
                {
                    errorStr = "Missing " + _tableDaily.fieldTime;
                    return false;
                }
            }

            if (! getValue(qry.value("VariableCode"), &varCode))
            {
                errorStr = "Missing VariableCode";
                return false;
            }

            meteoVariable variable = getDailyVarEnum(varCode);

            if (! _meteoGrid->meteoPointPointer(row, col)->setMeteoPointValueD(getCrit3DDate(date), variable, value))
            {
                errorStr = "Error in setMeteoPointValueD";
                return false;
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridDailyDataEnsemble(QString &errorStr, const QString& meteoPoint,
                                                         int memberNr, QDate first, QDate last)
{
    errorStr = "";

    if (!_meteoGrid->gridStructure().isEnsemble())
    {
        errorStr = "Grid structure has not ensemble field";
        return false;
    }

    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPoint + _tableDaily.postFix;
    QDate date;
    int varCode;
    float value;

    unsigned row, col;

    if (!_meteoGrid->findMeteoPointFromId(&row, &col, meteoPoint.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return false;
    }

    int numberOfDays = first.daysTo(last) + 1;
    _meteoGrid->meteoPointPointer(row,col)->initializeObsDataD(numberOfDays, getCrit3DDate(first));

    QString statement = QString("SELECT * FROM `%1` WHERE `%2`>= '%3' AND `%2`<= '%4' AND MemberNr = '%5' ORDER BY `%2`")
                            .arg(tableD, _tableDaily.fieldTime, first.toString("yyyy-MM-dd"), last.toString("yyyy-MM-dd")).arg(memberNr);
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        while (qry.next())
        {
            if (!getValue(qry.value(_tableDaily.fieldTime), &date))
            {
                errorStr = "Missing fieldTime";
                return false;
            }

            if (!getValue(qry.value("VariableCode"), &varCode))
            {
                errorStr = "Missing VariableCode";
                return false;
            }

            if (!getValue(qry.value("Value"), &value))
            {
                errorStr = "Missing Value";
            }

            meteoVariable variable = getDailyVarEnum(varCode);

            if (! _meteoGrid->meteoPointPointer(row,col)->setMeteoPointValueD(getCrit3DDate(date), variable, value))
                return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridDailyDataFixedFields(QString &errorStr, QString meteoPoint, QDate first, QDate last)
{
    errorStr = "";

    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPoint + _tableDaily.postFix;
    QDate date;
    int varCode;
    float value;

    unsigned row, col;

    if (!_meteoGrid->findMeteoPointFromId(&row, &col, meteoPoint.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return false;
    }

    int numberOfDays = first.daysTo(last) + 1;
    _meteoGrid->meteoPointPointer(row,col)->initializeObsDataD(numberOfDays, getCrit3DDate(first));

    QString statement = QString("SELECT * FROM `%1` WHERE `%2` >= '%3' AND `%2` <= '%4' ORDER BY `%2`").arg(tableD,
                                    _tableDaily.fieldTime, first.toString("yyyy-MM-dd"), last.toString("yyyy-MM-dd"));
    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        while (qry.next())
        {
            if (!getValue(qry.value(_tableDaily.fieldTime), &date))
            {
                errorStr = "Missing fieldTime";
                return false;
            }

            for (unsigned int i=0; i < _tableDaily.varcode.size(); i++)
            {
                varCode = _tableDaily.varcode[i].varCode;
                if (!getValue(qry.value(_tableDaily.varcode[i].varField), &value))
                {
                    errorStr = "Missing VarField";
                }

                meteoVariable variable = getDailyVarEnum(varCode);

                if (! _meteoGrid->meteoPointPointer(row,col)->setMeteoPointValueD(getCrit3DDate(date), variable, value))
                    return false;
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridHourlyData(QSqlDatabase &myDb, const QString &meteoPointId, const QDateTime &firstDate,
                                                  const QDateTime &lastDate, QString &errorStr)
{
    errorStr = "";
    QString tableH = _tableHourly.prefix + meteoPointId + _tableHourly.postFix;

    unsigned row, col;
    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id: " + meteoPointId;
        return false;
    }

    Crit3DMeteoPoint* meteoPoint = _meteoGrid->meteoPointPointer(row, col);
    int numberOfDays = firstDate.date().daysTo(lastDate.date());
    int hourlyFraction = 1;
    meteoPoint->initializeObsDataH(hourlyFraction, numberOfDays, getCrit3DDate(firstDate.date()));

    if (firstDate.date() > _lastHourlyDate || lastDate.date() < _firstHourlyDate)
    {
        errorStr = "missing data";
        return false;
    }

    QSqlQuery qry(myDb);
    QString statement = QString("SELECT * FROM `%1` WHERE `%2` >= '%3' AND `%2` <= '%4' ORDER BY `%2`")
                                .arg(tableH, _tableHourly.fieldTime, firstDate.toString("yyyy-MM-dd HH:mm"),
                                lastDate.toString("yyyy-MM-dd HH:mm") );
    if(! qry.exec(statement))
    {
        errorStr = "Error in loading hourly data: " + qry.lastError().text();
        return false;
    }

    int varCode;
    float value;
    QDateTime dateTime;

    while (qry.next())
    {
        getValue(qry.value("Value"), &value);

        if (value != NODATA)
        {
            if (! getValue(qry.value(_tableHourly.fieldTime), &dateTime))
            {
                errorStr = "Missing " + _tableHourly.fieldTime;
                return false;
            }

            if (! getValue(qry.value("VariableCode"), &varCode))
            {
                errorStr = "Missing VariableCode";
                return false;
            }
            meteoVariable variable = getHourlyVarEnum(varCode);

            if (! meteoPoint->setMeteoPointValueH(getCrit3DDate(dateTime.date()), dateTime.time().hour(),
                                                  dateTime.time().minute(), variable, value))
            {
                errorStr = "Wrong VariableCode: " + QString::number(varCode);
                return false;
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridHourlyDataEnsemble(QString &errorStr, QString meteoPoint, int memberNr, QDateTime first, QDateTime last)
{
    errorStr = "";

    if (!_meteoGrid->gridStructure().isEnsemble())
    {
        errorStr = "Grid structure has not ensemble field";
        return false;
    }

    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPoint + _tableHourly.postFix;

    unsigned row, col;
    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPoint.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return false;
    }

    int numberOfDays = first.date().daysTo(last.date());
    _meteoGrid->meteoPointPointer(row, col)->initializeObsDataH(1, numberOfDays, getCrit3DDate(first.date()));

    QString statement = QString("SELECT * FROM `%1` WHERE `%2` >= '%3' AND `%2` <= '%4' AND MemberNr = '%5' ORDER BY `%2`")
                                .arg(tableH, _tableHourly.fieldTime, first.toString("yyyy-MM-dd hh:mm"), last.toString("yyyy-MM-dd hh:mm")).arg(memberNr);

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    QDateTime dateTime;
    int varCode;
    float value;

    while (qry.next())
    {
        if (! getValue(qry.value(_tableHourly.fieldTime), &dateTime))
        {
            errorStr = "Missing fieldTime";
            return false;
        }

        if (! getValue(qry.value("VariableCode"), &varCode))
        {
            errorStr = "Missing VariableCode";
            return false;
        }

        if (! getValue(qry.value("Value"), &value))
        {
            errorStr = "Missing Value";
        }

        meteoVariable variable = getHourlyVarEnum(varCode);

        if (! _meteoGrid->meteoPointPointer(row,col)->setMeteoPointValueH(getCrit3DDate(dateTime.date()), dateTime.time().hour(),
                                                                          dateTime.time().minute(), variable, value))
            return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridHourlyDataFixedFields(QString &errorStr, const QString &meteoPoint, const QDateTime &first, const QDateTime &last)
{
    errorStr = "";

    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPoint + _tableHourly.postFix;
    int varCode;
    float value;

    unsigned row, col;
    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPoint.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return false;
    }

    int numberOfDays = first.date().daysTo(last.date());
    _meteoGrid->meteoPointPointer(row, col)->initializeObsDataH(1, numberOfDays, getCrit3DDate(first.date()));

    QString statement = QString("SELECT * FROM `%1` WHERE `%2` >= '%3' AND `%2`<= '%4' ORDER BY `%2`")
                            .arg(tableH, _tableHourly.fieldTime, first.toString("yyyy-MM-dd hh:mm"), last.toString("yyyy-MM-dd hh:mm"));
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    QDateTime dateTime;
    while (qry.next())
    {
        if (! getValue(qry.value(_tableHourly.fieldTime), &dateTime))
        {
            errorStr = "Missing fieldTime";
            return false;
        }

        for (unsigned int i=0; i < _tableHourly.varcode.size(); i++)
        {
            varCode = _tableHourly.varcode[i].varCode;

            if (! getValue(qry.value(_tableHourly.varcode[i].varField), &value))
            {
                errorStr = "Missing value for varCode: " + QString::number(varCode);
            }
            meteoVariable variable = getHourlyVarEnum(varCode);

            if (! _meteoGrid->meteoPointPointer(row,col)->setMeteoPointValueH(getCrit3DDate(dateTime.date()), dateTime.time().hour(),
                                                                              dateTime.time().minute(), variable, value))
                return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridMonthlySingleDate(QSqlDatabase &myDb, const QString &meteoPointId,
                                                         const QDate &myDate, QString &errorStr)
{
    errorStr.clear();

    unsigned row, col;
    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id: " + meteoPointId;
        return false;
    }

    int year = myDate.year();
    short month = myDate.month();
    _meteoGrid->meteoPointPointer(row, col)->initializeObsDataM(1, month, year);

    if (myDate > _lastMonthlyDate || myDate < _firstMonthlyDate)
    {
        return false;
    }

    QSqlQuery qry(myDb);
    QString statement = QString("SELECT * FROM MonthlyData WHERE `PointCode` = '%1' AND `PragaYear`= %2 AND `PragaMonth`= %3")
                            .arg(meteoPointId).arg(year).arg(month);
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    int varCode;
    float value;
    while (qry.next())
    {
        if (! getValue(qry.value("VariableCode"), &varCode))
        {
            errorStr = "Missing VariableCode.";
            return false;
        }
        meteoVariable variable = getMonthlyVarEnum(varCode);

        getValue(qry.value("Value"), &value);

        if (! _meteoGrid->meteoPointPointer(row, col)->setMeteoPointValueM(getCrit3DDate(myDate), variable, value))
            return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridMonthlyData(QSqlDatabase &myDb, const QString meteoPointId,
                                                   QDate firstDate, QDate lastDate, QString &errorStr)
{
    errorStr.clear();

    // set day to 1 to better comparison
    firstDate.setDate(firstDate.year(), firstDate.month(), 1);
    lastDate.setDate(lastDate.year(), lastDate.month(), 1);

    unsigned row, col;
    if (!_meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return false;
    }

    int numberOfMonths = (lastDate.year()-firstDate.year())*12 + lastDate.month() - (firstDate.month()-1);
    Crit3DMeteoPoint* meteoPoint = _meteoGrid->meteoPointPointer(row,col);
    meteoPoint->initializeObsDataM(numberOfMonths, firstDate.month(), firstDate.year());

    if (firstDate > _lastMonthlyDate || lastDate < _firstMonthlyDate)
        return false;

    QString table = "MonthlyData";
    QSqlQuery qry(myDb);
    QString statement = QString("SELECT PragaYear, PragaMonth, VariableCode, Value FROM `%1` "
                                "WHERE PragaYear BETWEEN %2 AND %3 AND PointCode='%4' "
                                "ORDER BY PragaYear, PragaMonth")
                            .arg(table)
                            .arg(firstDate.year())
                            .arg(lastDate.year())
                            .arg(meteoPointId);
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    QDate date;
    float value;
    int year, month, varCode;

    while (qry.next())
    {
        if (! getValue(qry.value("PragaYear"), &year))
        {
            errorStr = "Missing PragaYear";
            return false;
        }

        if (! getValue(qry.value("PragaMonth"), &month))
        {
            errorStr = "Missing PragaMonth";
            return false;
        }

        date.setDate(year,month, 1);
        if (date < firstDate || date > lastDate)
            continue;

        if (! getValue(qry.value("VariableCode"), &varCode))
        {
            errorStr = "Missing VariableCode";
            return false;
        }

        if (! getValue(qry.value("Value"), &value))
        {
            errorStr = "Missing Value";

        }

        if (isEqual(value, NODATA))
            continue;

        meteoVariable variable = getMonthlyVarEnum(varCode);

        if (! meteoPoint->setMeteoPointValueM(getCrit3DDate(date), variable, value))
            return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::loadGridAllMonthlyData(QString &errorStr, QDate firstDate, QDate lastDate)
{
    errorStr = "";
    QString table = "MonthlyData";

    // set day to 1 to better comparison
    firstDate.setDate(firstDate.year(), firstDate.month(), 1);
    lastDate.setDate(lastDate.year(), lastDate.month(), 1);
    int numberOfMonths = (lastDate.year()-firstDate.year())*12 + lastDate.month() - (firstDate.month()-1);

    if (firstDate > _lastMonthlyDate || lastDate < _firstMonthlyDate)
    {
        return false;
    }

    // init all monthly data
    for (int row = 0; row < gridStructure().header().nrRows; row++)
    {
        for (int col = 0; col < gridStructure().header().nrCols; col++)
        {
            _meteoGrid->meteoPointPointer(row,col)->initializeObsDataM(numberOfMonths, firstDate.month(), firstDate.year());
        }
    }

    QSqlQuery qry(_db);
    QDate monthDate;
    unsigned row, col;
    int year, month, varCode;
    int lastVarCode = NODATA;
    meteoVariable variable = noMeteoVar;
    QString pointCode, lastPointCode;
    float value;

    QString statement = QString("SELECT * FROM `%1` WHERE `PragaYear` BETWEEN %2 AND %3 ORDER BY `PointCode`").arg(table).arg(firstDate.year()).arg(lastDate.year());
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        while (qry.next())
        {
            if (! getValue(qry.value("PragaYear"), &year))
            {
                errorStr = "Missing PragaYear";
                return false;
            }

            if (! getValue(qry.value("PragaMonth"), &month))
            {
                errorStr = "Missing PragaMonth";
                return false;
            }

            monthDate.setDate(year, month, 1);
            if (monthDate < firstDate || monthDate > lastDate)
            {
                continue;
            }

            if (! getValue(qry.value("PointCode"), &pointCode))
            {
                errorStr = "Missing PointCode";
                return false;
            }

            if (pointCode != lastPointCode)     // new point
            {
                if (! _meteoGrid->findMeteoPointFromId(&row, &col, pointCode.toStdString()) )
                {
                    continue;
                }
                lastPointCode = pointCode;
            }

            if (! getValue(qry.value("VariableCode"), &varCode))
            {
                errorStr = "Missing VariableCode: " + QString::number(varCode);
                return false;
            }

            if (varCode != lastVarCode)     // new var
            {
                variable = getMonthlyVarEnum(varCode);
                lastVarCode = varCode;
            }

            if (! getValue(qry.value("Value"), &value))
            {
                errorStr = "Missing Value";
            }

            if (! _meteoGrid->meteoPointPointer(row, col)->setMeteoPointValueM(getCrit3DDate(monthDate), variable, value))
            {
                errorStr = "Error in setMeteoPointValueM()";
                return false;
            }
        }
    }

    return true;
}


std::vector<float> Crit3DMeteoGridDbHandler::loadGridDailyVar(const QString &meteoPointId, meteoVariable variable, const QDate &first,
                                                              const QDate &last, QDate &firstDateDB, QString &errorStr)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointId + _tableDaily.postFix;
    std::vector<float> dailyVarList;

    int varCode = getDailyVarCode(variable);
    if (varCode == NODATA)
    {
        errorStr = "The variable does not exist in this meteo grid";
        return dailyVarList;
    }

    unsigned row, col;
    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return dailyVarList;
    }

    QString statement = QString("SELECT `%3`,`Value` FROM `%1` "
                                "WHERE VariableCode = '%2' AND `%3` >= '%4' AND `%3`<= '%5' "
                                "ORDER BY `%3`").arg(tableD).arg(varCode)
                                .arg(_tableDaily.fieldTime, first.toString("yyyy-MM-dd"), last.toString("yyyy-MM-dd"));

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return dailyVarList;
    }

    // read first date
    if (! qry.first())
    {
        errorStr = qry.lastError().text();
        return dailyVarList;
    }

    if (! getValue(qry.value(_tableDaily.fieldTime), &firstDateDB))
    {
        errorStr = "Missing first date";
        return dailyVarList;
    }

    // read last date
    QDate lastDateDB;
    qry.last();
    if (! getValue(qry.value(_tableDaily.fieldTime), &lastDateDB))
    {
        errorStr = "Missing last date";
        return dailyVarList;
    }

    // resize vector
    int nrValues = int(firstDateDB.daysTo(lastDateDB)) + 1;
    dailyVarList.resize(unsigned(nrValues));
    for (unsigned int i = 0; i < dailyVarList.size(); i++)
    {
        dailyVarList[i] = NODATA;
    }

    // assign values
    float value;
    qry.first();
    do
    {
        QDate currentDate = qry.value(_tableDaily.fieldTime).toDate();
        int currentIndex = int(firstDateDB.daysTo(currentDate));
        if (getValue(qry.value("Value"), &value))
        {
            dailyVarList[unsigned(currentIndex)] = value;
        }
    } while (qry.next());

    return dailyVarList;
}


std::vector<float> Crit3DMeteoGridDbHandler::exportAllDataVar(QString &errorStr, frequencyType frequency,
                                                              meteoVariable variable, const QString &id,
                                                              const QDateTime &firstTime, const QDateTime &lastTime,
                                                              std::vector<QString> &dateStrList)
{
    std::vector<float> allDataVarList;
    QString statement;
    bool isTavg = false;

    if (frequency == daily)
    {
        const int idVar = getDailyVarCode(variable);
        if (idVar == NODATA)
        {
            if (variable == dailyAirTemperatureAvg)
                isTavg = true;
            else
            {
                errorStr = "The variable does not exist in this meteo grid";
                return allDataVarList;
            }
        }

        const QString tableName = _tableDaily.prefix + id + _tableDaily.postFix;
        const QString startDate = firstTime.date().toString("yyyy-MM-dd");
        const QString endDate = lastTime.date().toString("yyyy-MM-dd");

        if (isTavg)
        {
            const int idTmin = getDailyVarCode(dailyAirTemperatureMin);
            const int idTmax = getDailyVarCode(dailyAirTemperatureMax);
            if (idTmin == NODATA || idTmax == NODATA)
            {
                errorStr = "Temperature does not exist in this meteo grid";
                return allDataVarList;
            }

            statement = QString("SELECT `%4`, AVG(Value) AS Value FROM `%1` "
                                "WHERE VariableCode IN (%2,%3) "
                                "AND `%4` BETWEEN '%5' AND '%6' "
                                "GROUP BY `%4` "
                                "ORDER BY `%4` ASC")
                            .arg(tableName).arg(idTmin).arg(idTmax)
                            .arg(_tableDaily.fieldTime, startDate, endDate);
        }
        else
        {
            statement = QString( "SELECT `%3`, Value FROM `%1` "
                                "WHERE VariableCode = %2 "
                                "AND `%3` BETWEEN '%4' AND '%5' "
                                "ORDER BY `%3` ASC")
                            .arg(tableName).arg(idVar)
                            .arg(_tableDaily.fieldTime, startDate, endDate);
        }
    }
    else if (frequency == hourly)
    {
        const int idVar = getHourlyVarCode(variable);
        if (idVar == NODATA)
        {
            errorStr = "The variable does not exist in this meteo grid";
            return allDataVarList;
        }

        const QString tableName = _tableHourly.prefix + id + _tableHourly.postFix;
        const QString startDate = firstTime.date().toString("yyyy-MM-dd") + " " + firstTime.time().toString("hh:mm");
        const QString endDate = lastTime.date().toString("yyyy-MM-dd") + " " + lastTime.time().toString("hh:mm");

        statement = QString( "SELECT * FROM `%1` WHERE VariableCode = '%2' AND `%3` >= '%4' AND `%3`<= '%5' ORDER BY `%3` ASC")
                        .arg(tableName).arg(idVar).arg(_tableHourly.fieldTime, startDate, endDate);
    }
    else
    {
        errorStr = "Frequency should be daily or hourly";
        return allDataVarList;
    }

    QSqlQuery myQuery(_db);
    if(! myQuery.exec(statement))
    {
        errorStr = myQuery.lastError().text();
        return allDataVarList;
    }

    while (myQuery.next())
    {
        QString currentDateStr;

        if (frequency == daily)
        {
            QDate date;
            if (! getValue(myQuery.value(_tableDaily.fieldTime), &date))
            {
                errorStr = "Missing fieldTime";
                return allDataVarList;
            }

            currentDateStr = date.toString("yyyy-MM-dd");
        }
        else if (frequency == hourly)
        {
            Crit3DTime dateTime;
            if (! getValueCrit3DTime(myQuery.value(_tableHourly.fieldTime), &dateTime))
            {
                errorStr = "Missing fieldTime";
                return allDataVarList;
            }

            currentDateStr = QString::fromStdString(dateTime.toISOString());
        }

        dateStrList.push_back(currentDateStr);

        const float value = myQuery.value("Value").toFloat();
        allDataVarList.push_back(value);
    }

    return allDataVarList;
}


std::vector<float> Crit3DMeteoGridDbHandler::loadGridDailyVarFixedFields(const QString &meteoPointId, meteoVariable variable,
                                                                         const QDate &first, const QDate &last, QDate &firstDateDB, QString &errorStr)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointId + _tableDaily.postFix;
    QDate date, previousDate;

    std::vector<float> dailyVarList;

    float value;
    int firstRow = 1;
    QString varField;

    int varCode = getDailyVarCode(variable);

    if (varCode == NODATA)
    {
        errorStr = "The variable does not exist in this meteo grid";
        return dailyVarList;
    }

    for (unsigned int i=0; i < _tableDaily.varcode.size(); i++)
    {
        if(_tableDaily.varcode[i].varCode == varCode)
        {
            varField = _tableDaily.varcode[i].varField.toLower();
            break;
        }
    }

    QString statement = QString("SELECT `%1`, `%2` FROM `%3` WHERE `%1` >= '%4' AND `%1` <= '%5' ORDER BY `%1`")
                                .arg(_tableDaily.fieldTime, varField, tableD, first.toString("yyyy-MM-dd"), last.toString("yyyy-MM-dd"));
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
    }
    else
    {
        while (qry.next())
        {
            if (firstRow)
            {
                if (! getValue(qry.value(_tableDaily.fieldTime), &firstDateDB))
                {
                    errorStr = "Missing fieldTime";
                    return dailyVarList;
                }

                if (! getValue(qry.value(varField), &value))
                {
                    errorStr = "Missing Value";
                }
                dailyVarList.push_back(value);
                previousDate = firstDateDB;
                firstRow = 0;
            }
            else
            {
                if (! getValue(qry.value(_tableDaily.fieldTime), &date))
                {
                    errorStr = "Missing fieldTime";
                    return dailyVarList;
                }

                int missingDate = previousDate.daysTo(date);
                for (int i =1; i<missingDate; i++)
                {
                    dailyVarList.push_back(NODATA);
                }

                if (! getValue(qry.value(varField), &value))
                {
                    errorStr = "Missing Value";
                }
                dailyVarList.push_back(value);
                previousDate = date;
            }
        }
    }

    return dailyVarList;
}


std::vector<float> Crit3DMeteoGridDbHandler::loadGridHourlyVar(meteoVariable variable, const QString& meteoPointId,
                                                               const QDateTime &firstTime, const QDateTime &lastTime,
                                                               QDateTime &firstDateTimeDB, QString &errorStr)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointId + _tableHourly.postFix;

    std::vector<float> hourlyVarList;
    unsigned row, col;

    int varCode = getHourlyVarCode(variable);
    if (varCode == NODATA)
    {
        errorStr = "The variable does not exist in this meteo grid";
        return hourlyVarList;
    }

    if (! _meteoGrid->findMeteoPointFromId(&row, &col, meteoPointId.toStdString()) )
    {
        errorStr = "Missing MeteoPoint id";
        return hourlyVarList;
    }

    QString statement = QString("SELECT * FROM `%1` WHERE VariableCode = '%2' AND `%3` >= '%4' AND `%3` <= '%5' ORDER BY `%3`")
                            .arg(tableH).arg(varCode)
                            .arg(_tableHourly.fieldTime, firstTime.toString("yyyy-MM-dd hh:mm"), lastTime.toString("yyyy-MM-dd hh:mm"));
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return hourlyVarList;
    }

    float value;
    QDateTime dateTime, previousDateTime;
    bool isFirst = true;

    while (qry.next())
    {
        if (! getValue(qry.value(_tableHourly.fieldTime), &dateTime))
        {
            errorStr = "Missing fieldTime";
            return hourlyVarList;
        }

        if (! isFirst)
        {
            int missingHours = previousDateTime.secsTo(dateTime) / 3600;
            for (int i = 1; i < missingHours; i++)
            {
                hourlyVarList.push_back(NODATA);
            }
        }
        else
        {
            // store first datetime
            firstDateTimeDB = dateTime;
            isFirst = false;
        }

        getValue(qry.value("Value"), &value);

        hourlyVarList.push_back(value);
        previousDateTime = dateTime;
    }

    return hourlyVarList;
}


std::vector<float> Crit3DMeteoGridDbHandler::loadGridHourlyVarFixedFields(meteoVariable variable, const QString &meteoPointId,
                                                                          const QDateTime &firstTime, const QDateTime &lastTime,
                                                                          QDateTime &firstDateTimeDB, QString &errorStr)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointId + _tableHourly.postFix;

    std::vector<float> hourlyVarList;
    QString varField;

    int varCode = getHourlyVarCode(variable);

    if (varCode == NODATA)
    {
        errorStr = "The variable does not exist in this meteo grid";
        return hourlyVarList;
    }

    for (unsigned int i=0; i < _tableHourly.varcode.size(); i++)
    {
        if(_tableHourly.varcode[i].varCode == varCode)
        {
            varField = _tableHourly.varcode[i].varField.toLower();
            break;
        }
    }

    QString statement = QString("SELECT `%1`, `%2` FROM `%3` WHERE `%1` >= '%4' AND `%1` <= '%5' ORDER BY `%1`")
                            .arg(_tableHourly.fieldTime, varField, tableH, firstTime.toString("yyyy-MM-dd hh:mm"),
                            lastTime.toString("yyyy-MM-dd hh:mm"));

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
    }

    float value;
    QDateTime dateTime, previousDateTime;
    bool isFirst = true;

    while (qry.next())
    {
        if (! getValue(qry.value(_tableHourly.fieldTime), &dateTime))
        {
            errorStr = "Missing fieldTime";
            return hourlyVarList;
        }

        if (! isFirst)
        {
            int missingHours = previousDateTime.secsTo(dateTime) / 3600;
            for (int i=1; i < missingHours; i++)
            {
                hourlyVarList.push_back(NODATA);
            }
        }
        else
        {
            // store first datetime
            firstDateTimeDB = dateTime;
            isFirst = false;
        }

        getValue(qry.value(varField), &value);

        hourlyVarList.push_back(value);
        previousDateTime = dateTime;
    }

    return hourlyVarList;
}


bool Crit3DMeteoGridDbHandler::saveCellGridDailyData(QString &errorStr, const QString &meteoPointID, int row, int col, const QDate &firstDate, const QDate &lastDate,
                                                     QList<meteoVariable> meteoVariableList, Crit3DMeteoSettings *meteoSettings)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                                "(%2 date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(%2,VariableCode))").arg(tableD, _tableDaily.fieldTime);

    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("REPLACE INTO `%1` VALUES")).arg(tableD);

        foreach (meteoVariable meteoVar, meteoVariableList)
            if (getVarFrequency(meteoVar) == daily)
            {
                int varCode = getDailyVarCode(meteoVar);
                for (QDate date = firstDate; date <= lastDate; date = date.addDays(1))
                {
                    float value = meteoGrid()->getMeteoPoint(row, col).getMeteoPointValueD(getCrit3DDate(date), meteoVar, meteoSettings);
                    QString valueS = QString("'%1'").arg(double(value));
                    if (isEqual(value, NODATA)) valueS = "NULL";

                    statement += QString(" ('%1','%2',%3),").arg(date.toString("yyyy-MM-dd")).arg(varCode).arg(valueS);
                }
            }

        statement = statement.left(statement.length() - 1);

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


// warning: delete all previous data
bool Crit3DMeteoGridDbHandler::deleteAndWriteCellGridDailyData(QString &errorStr, const QString &meteoPointID, int row, int col,
                                                               const QDate & firstDate, const QDate &lastDate,
                                                               QList<meteoVariable> meteoVariableList, Crit3DMeteoSettings *meteoSettings)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;

    QString statement = QString("DROP TABLE `%1`").arg(tableD);
    qry.exec(statement);

    statement = QString("CREATE TABLE `%1`(%2 date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(%2,VariableCode))").arg(tableD, _tableDaily.fieldTime);
    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    statement =  QString(("INSERT INTO `%1` VALUES")).arg(tableD);

    foreach (meteoVariable meteoVar, meteoVariableList)
    {
        if (getVarFrequency(meteoVar) == daily)
        {
            int varCode = getDailyVarCode(meteoVar);
            for (QDate date = firstDate; date <= lastDate; date = date.addDays(1))
            {
                float value = meteoGrid()->getMeteoPoint(row, col).getMeteoPointValueD(getCrit3DDate(date), meteoVar, meteoSettings);
                QString valueS = QString("'%1'").arg(double(value));
                if (isEqual(value, NODATA)) valueS = "NULL";

                statement += QString(" ('%1','%2',%3),").arg(date.toString("yyyy-MM-dd")).arg(varCode).arg(valueS);
            }
        }
    }

    statement = statement.left(statement.length() - 1);
    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellGridDailyDataEnsemble(QString &errorStr, QString meteoPointID, int row, int col, QDate firstDate, QDate lastDate,
                                                     QList<meteoVariable> meteoVariableList, int memberNr, Crit3DMeteoSettings* meteoSettings)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                                "(%2 date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), MemberNr int(11), PRIMARY KEY(%2,VariableCode,MemberNr))").arg(tableD, _tableDaily.fieldTime);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("REPLACE INTO `%1` (%2, VariableCode, Value, MemberNr) VALUES ")).arg(tableD, _tableDaily.fieldTime);

        foreach (meteoVariable meteoVar, meteoVariableList)
            if (getVarFrequency(meteoVar) == daily)
            {
                for (QDate date = firstDate; date <= lastDate; date = date.addDays(1))
                {
                    float value = meteoGrid()->getMeteoPoint(row, col).getMeteoPointValueD(getCrit3DDate(date), meteoVar, meteoSettings);
                    QString valueS = QString("'%1'").arg(value);
                    if (isEqual(value, NODATA)) valueS = "NULL";

                    int varCode = getDailyVarCode(meteoVar);

                    statement += QString(" ('%1','%2',%3,'%4'),").arg(date.toString("yyyy-MM-dd")).arg(varCode).arg(valueS).arg(memberNr);
                }
            }

        statement = statement.left(statement.length() - 1);

        if( !qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}

bool Crit3DMeteoGridDbHandler::saveListHourlyData(QString &errorStr, const QString &meteoPointID,
                                                  const QDateTime &firstDateTime, meteoVariable meteoVar,
                                                  const QList<float> &values)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;
    int varCode = getHourlyVarCode(meteoVar);

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                                "(%2 datetime, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(%2,VariableCode))").arg(tableH, _tableHourly.fieldTime);

    qry.exec(statement);
    int nHours = values.size();

    QDateTime last = firstDateTime.addSecs(3600*(nHours-1));
    statement = QString("DELETE FROM `%1` WHERE %2 BETWEEN CAST('%3' AS DATETIME) "
                        "AND CAST('%4' AS DATETIME) AND VariableCode = '%5'")
                        .arg(tableH, _tableHourly.fieldTime, firstDateTime.toString("yyyy-MM-dd hh:mm:00"),
                         last.toString("yyyy-MM-dd hh:mm:00")).arg(varCode);
    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("INSERT INTO `%1` (%2, VariableCode, Value) VALUES ")).arg(tableH, _tableHourly.fieldTime);
        for (int i = 0; i<values.size(); i++)
        {
            float value = values[i];
            QString valueStr = QString("'%1'").arg(value);
            QDateTime date = firstDateTime.addSecs(3600*i);
            if (isEqual(value, NODATA))
            {
                valueStr = "NULL";
            }

            statement += QString(" ('%1','%2',%3),").arg(date.toString("yyyy-MM-dd hh:mm:00")).arg(varCode).arg(valueStr);
        }

        statement = statement.left(statement.length() - 1);
        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveListDailyData(QString &errorStr, const QString &meteoPointID,
                                                 const QDate &firstDate, meteoVariable meteoVar,
                                                 const QList<float> &values, bool reverseOrder)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;
    int varCode = getDailyVarCode(meteoVar);
    int nDays = values.size();

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                       "(%2 date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(%2,VariableCode))").arg(tableD, _tableDaily.fieldTime);
    qry.exec(statement);

    // delete old data
    QDate lastDate = firstDate.addDays(nDays-1);
    statement = QString("DELETE FROM `%1` WHERE %2 BETWEEN CAST('%3' AS DATE) AND CAST('%4' AS DATE) AND VariableCode = '%5'")
                            .arg(tableD, _tableDaily.fieldTime, firstDate.toString("yyyy-MM-dd"), lastDate.toString("yyyy-MM-dd")).arg(varCode);

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }

    // write data
    statement =  QString(("INSERT INTO `%1` (%2, VariableCode, Value) VALUES ")).arg(tableD, _tableDaily.fieldTime);
    for (int i = 0; i < values.size(); i++)
    {
        float value;
        if (reverseOrder)
        {
            value = values[values.size()-1-i];  // reverse order
        }
        else
        {
            value = values[i];
        }
        QString dateStr = firstDate.addDays(i).toString("yyyy-MM-dd");

        QString valueS = QString("'%1'").arg(value);
        if (isEqual(value, NODATA))
            valueS = "NULL";

        statement += QString(" ('%1','%2',%3),").arg(dateStr).arg(varCode).arg(valueS);
    }

    statement = statement.left(statement.length() - 1);

    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


// format: date (yyyy-mm-dd), variables
// filename: meteo point ID
bool Crit3DMeteoGridDbHandler::importDailyDataCsv(QString &errorStr, const QString &csvFileName, QList<QString> &meteoVarList)
{
    // check variables list
    std::vector<int> varCodeList;
    for (int i = 0; i < meteoVarList.size(); i++)
    {
        meteoVariable meteoVar = getKeyMeteoVarMeteoMap(MapDailyMeteoVarToString, meteoVarList[i].toStdString());
        int varCode = getDailyVarCode(meteoVar);
        if (varCode == NODATA)
        {
            errorStr = "Wrong variable: " + meteoVarList[i];
            return false;
        }
        varCodeList.push_back(varCode);
    }
    int nrVariables = (int)varCodeList.size();

    // open csv file
    QFile myFile(csvFileName);
    if(! myFile.open (QIODevice::ReadOnly))
    {
        errorStr = myFile.errorString();
        return false;
    }

    // initialize insert query
    QString meteoPointID = QFileInfo(csvFileName).baseName();
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;
    QString insertStatement = QString(("INSERT INTO `%1` (%2, VariableCode, Value) VALUES ")).arg(tableD, _tableDaily.fieldTime);

    // read data
    QTextStream myStream (&myFile);
    QList<QString> valueStrList;
    QString firstDateStr = "";
    QString lastDateStr = "";
    int nrRow = 0;
    bool isFirst = true;

    while(! myStream.atEnd())
    {
        valueStrList = myStream.readLine().split(',');
        // skip header
        if (nrRow > 0)
        {
            // check date
            QString dateStr = valueStrList.at(0);
            QDate myDate = QVariant(dateStr).toDate();

            // skip void lines and invalid dates
            if (valueStrList.size() > nrVariables && myDate.isValid())
            {
                for(int i = 0; i < nrVariables; ++i)
                {
                    // first value is date
                    QString valueStr = valueStrList.at(i+1);
                    if (! valueStr.isEmpty())
                    {
                        if (valueStr == "-9999" || valueStr == "-999.9" || valueStr == " ")
                            valueStr = "";
                    }
                    if (! valueStr.isEmpty())
                    {
                        // check value
                        bool isOk;
                        valueStr.toFloat(&isOk);
                        if (isOk)
                        {
                            if (isFirst)
                            {
                                firstDateStr = dateStr;
                                isFirst = false;
                            }
                            else
                            {
                                lastDateStr = dateStr;
                            }
                            insertStatement += QString(" ('%1','%2',%3),").arg(dateStr).arg(varCodeList[i]).arg(valueStr);
                        }
                    }
                }
            }
        }
        nrRow++;
    }

    // remove last comma
    insertStatement.chop(1);
    myFile.close ();

    // at least two valid data
    if (firstDateStr.isEmpty() || lastDateStr.isEmpty())
    {
        errorStr = "Missing data";
        return false;
    }

    // create table
    QSqlQuery qry(_db);
    QString createStatement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                                "(%2 date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(%2, VariableCode))")
                                  .arg(tableD, _tableDaily.fieldTime);

    if(! qry.exec(createStatement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    // delete old data
    QString varCodeStr;
    for (std::size_t i = 0; i < varCodeList.size(); i++)
    {
        varCodeStr += QString::number(varCodeList[i]);
        if (i < (varCodeList.size() -1))
        {
            varCodeStr += ",";
        }
    }

    QString deleteStatement = QString("DELETE FROM `%1` WHERE %2 BETWEEN CAST('%3' AS DATE) AND CAST('%4' AS DATE) "
                                      "AND VariableCode in (%5)") .arg(tableD, _tableDaily.fieldTime, firstDateStr, lastDateStr, varCodeStr);

    if(! qry.exec(deleteStatement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    // insert data
    if(! qry.exec(insertStatement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveListDailyDataEnsemble(QString &errorStr, const QString &meteoPointID,
                                                         const QDate &date, meteoVariable meteoVar,
                                                         const QList<float> &values)
{
    if (! date.isValid())
    {
        errorStr = "Invalid date.";
        return false;
    }

    if (meteoPointID.isEmpty())
    {
        errorStr = "Invalid meteo point ID.";
        return false;
    }

    if (values.isEmpty())
    {
        errorStr = "Empty ensemble values.";
        return false;
    }

    QSqlQuery qry(_db);

    const QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;

    const int varCode = getDailyVarCode(meteoVar);

    // Create table
    QString statement =
        QString("CREATE TABLE IF NOT EXISTS `%1` "
                "(%2 date, "
                "VariableCode tinyint(3) UNSIGNED, "
                "Value float(6,1), "
                "MemberNr int(11), "
                "PRIMARY KEY(%2,VariableCode,MemberNr))")
            .arg(tableD, _tableDaily.fieldTime);

    if (! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    // Remove existing ensemble for this date and variable
    statement = QString("DELETE FROM `%1` "
                        "WHERE %2 = DATE('%3') "
                        "AND VariableCode = '%4'")
                        .arg(tableD, _tableDaily.fieldTime, date.toString("yyyy-MM-dd"))
                        .arg(varCode);

    if (! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    // Insert ensemble values
    statement = QString("INSERT INTO `%1` "
                        "(%2, VariableCode, Value, MemberNr) VALUES ")
                        .arg(tableD, _tableDaily.fieldTime);

    for (int i = 0; i < values.size(); ++i)
    {
        const float value = values[i];

        // QMultiMap::values() returns equal-key values in reverse
        // insertion order, therefore restore the original member number.
        const int memberNr = values.size() - i;

        QString valueStr;

        if (isEqual(value, NODATA))
            valueStr = "NULL";
        else
            valueStr = QString::number(value, 'f', 1);

        statement += QString("('%1','%2',%3,'%4'),")
                            .arg(date.toString("yyyy-MM-dd"))
                            .arg(varCode)
                            .arg(valueStr)
                            .arg(memberNr);
    }

    // Remove final comma
    statement.chop(1);

    if (! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::cleanDailyOldData(QString &errorStr, const QDate &myDate)
{
    const QString statement = QString("SHOW TABLES LIKE '%1%%2'")
                                .arg(_tableDaily.prefix, _tableDaily.postFix);

    QSqlQuery tablesQuery(_db);

    if (! tablesQuery.exec(statement))
    {
        errorStr = tablesQuery.lastError().text();
        return false;
    }

    if (! _db.transaction())
    {
        errorStr = _db.lastError().text();
        return false;
    }

    QSqlQuery deleteQuery(_db);

    const QString dateString = myDate.toString("yyyy-MM-dd");

    while (tablesQuery.next())
    {
        const QString tableName = tablesQuery.value(0).toString();

        const QString deleteStatement =
            QString("DELETE FROM `%1` WHERE `%2` < '%3'")
                    .arg(tableName, _tableDaily.fieldTime, dateString);

        if (! deleteQuery.exec(deleteStatement))
        {
            errorStr = deleteQuery.lastError().text();
            _db.rollback();
            return false;
        }
    }

    if (! _db.commit())
    {
        errorStr = _db.lastError().text();
        _db.rollback();
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellGridDailyDataFF(QString &errorStr, const QString &meteoPointID,
                                                       int row, int col, const QDate &firstDate, const QDate &lastDate,
                                                       Crit3DMeteoSettings *meteoSettings)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;
    QString tableFields;

    for (unsigned int i=0; i < _tableDaily.varcode.size(); i++)
    {
        QString var = _tableDaily.varcode[i].varPragaName;
        QString type = _mapDailyMySqlVarType[getMeteoVar(var.toStdString())];
        QString varFieldItem = _tableDaily.varcode[i].varField;
        tableFields = tableFields  + ", " + varFieldItem.toLower() + " " + type;
    }

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`").arg(tableD) + QString("(`%1` date ").arg(_tableDaily.fieldTime) + tableFields + QString(", PRIMARY KEY(`%1`))").arg(_tableDaily.fieldTime);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("REPLACE INTO `%1` VALUES")).arg(tableD);
        int nrDays = firstDate.daysTo(lastDate) + 1;
        for (int i = 0; i < nrDays; i++)
        {
            QDate date = firstDate.addDays(i);
            statement += QString(" ('%1',").arg(date.toString("yyyy-MM-dd"));
            for (unsigned int j = 0; j < _tableDaily.varcode.size(); j++)
            {
                float value = meteoGrid()->getMeteoPoint(row,col).getMeteoPointValueD(getCrit3DDate(date), getDailyVarEnum(_tableDaily.varcode[j].varCode), meteoSettings);

                QString valueS = QString("'%1'").arg(value);
                if (value == NODATA)
                    valueS = "NULL";

                statement += QString("%1,").arg(valueS);
            }
            statement = statement.left(statement.length() - 1);
            statement += QString("),");
        }
        statement = statement.left(statement.length() - 1);

        if( !qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellCurrentGridDailyList(const QString &meteoPointID, const QList<QString> &listEntries, QString& errorStr)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`%2` date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(`%2`,VariableCode))")
                                .arg(tableD, _tableDaily.fieldTime);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement = QString("REPLACE INTO `%1` VALUES ").arg(tableD);
        statement = statement + listEntries.join(",");

        if(! qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellCurrentGridHourlyList(const QString &meteoPointID, const QList<QString> &listEntries, QString &errorStr)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`%2` datetime, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(`%2`,VariableCode))")
                                .arg(tableH, _tableHourly.fieldTime);
    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement = QString("REPLACE INTO `%1` VALUES ").arg(tableH);
        statement = statement + listEntries.join(",");

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellCurrentGridDaily(QString &errorStr, const QString &meteoPointID,
                                                        const QDate &myDate, int varCode, float value)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;


    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`%2` date, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(`%2`,VariableCode))").arg(tableD, _tableDaily.fieldTime);

    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        QString valueStr = QString("'%1'").arg(value);
        if (value == NODATA)
            valueStr = "NULL";

        statement = QString("REPLACE INTO `%1` VALUES ('%2','%3',%4)")
                        .arg(tableD, myDate.toString("yyyy-MM-dd")).arg(varCode).arg(valueStr);

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellCurrentGridDailyFF(QString& errorStr, QString meteoPointID, QDate date,
                                                          QString varPragaName, float value)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPointID + _tableDaily.postFix;
    QString tableFields;
    QString varField;

    for (unsigned int i=0; i < _tableDaily.varcode.size(); i++)
    {
        QString var = _tableDaily.varcode[i].varPragaName;
        if (var == varPragaName)
        {
            varField = _tableDaily.varcode[i].varField;
        }
        QString type = _mapDailyMySqlVarType[getMeteoVar(var.toStdString())];

        QString varFieldItem = _tableDaily.varcode[i].varField;
        tableFields = tableFields  + ", " + varFieldItem.toLower() + " " + type;
    }


    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`").arg(tableD) + QString("(%1 date ").arg(_tableDaily.fieldTime) + tableFields + QString(", PRIMARY KEY(%1))").arg(_tableDaily.fieldTime);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {

        QString valueS = QString("'%1'").arg(value);
        if (value == NODATA)
            valueS = "NULL";

        statement = QString("INSERT INTO `%1` (`%2`, `%3`) VALUES ('%4',%5) ON DUPLICATE KEY UPDATE `%3`= %5")
                        .arg(tableD, _tableDaily.fieldTime, varField.toLower(), date.toString("yyyy-MM-dd"), valueS);

        if( !qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }

    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellGridMonthlyData(QString &errorStr, const QString &meteoPointID, int row, int col,
                                                       QDate firstDate, QDate lastDate, const QList<meteoVariable> &meteoVariableList)
{
    QSqlQuery qry(_db);
    QString table = "MonthlyData";

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1`"
                                "(PragaYear smallint(4) UNSIGNED, PragaMonth tinyint(2) UNSIGNED, PointCode VARCHAR(6), "
                                "VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(PragaYear,PragaMonth,PointCode,VariableCode))").arg(table);

    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("REPLACE INTO `%1` VALUES")).arg(table);

        // set day=1 to better comparison
        firstDate.setDate(firstDate.year(),firstDate.month(),1);
        lastDate.setDate(lastDate.year(),lastDate.month(),1);

        foreach (meteoVariable meteoVar, meteoVariableList)
            if (getVarFrequency(meteoVar) == monthly)
            {
                for (QDate date = firstDate; date<=lastDate; date = date.addMonths(1))
                {
                    float value = meteoGrid()->getMeteoPoint(row, col).getMeteoPointValueM(getCrit3DDate(date), meteoVar);
                    QString valueStr = QString("'%1'").arg(value);

                    if (isEqual(value, NODATA))
                        valueStr = "NULL";

                    int varCode = getMonthlyVarCode(meteoVar);

                    statement += QString(" (%1,%2,'%3','%4',%5),").arg(date.year()).arg(date.month()).arg(meteoPointID).arg(varCode).arg(valueStr);
                }
            }

        statement = statement.left(statement.length() - 1);

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveGridData(QString &errorStr, const QDateTime &firstTime,
                                            const QDateTime &lastTime, QList<meteoVariable> meteoVariableList,
                                            Crit3DMeteoSettings *meteoSettings)
{
    std::string id;
    meteoVariable var;
    frequencyType freq;
    bool isHourly = false, isDaily = false;

    foreach (var, meteoVariableList)
    {
        freq = getVarFrequency(var);
        if (freq == hourly) isHourly = true;
        if (freq == daily) isDaily = true;
    }

    QDate lastDate = lastTime.date();
    if (lastTime.time().hour() == 0) lastDate = lastDate.addDays(-1);

    for (int row = 0; row < gridStructure().header().nrRows; row++)
    {
        for (int col = 0; col < gridStructure().header().nrCols; col++)
        {
            if (meteoGrid()->getMeteoPointActiveId(row, col, id))
            {
                if (! gridStructure().isFixedFields())
                {
                    if (isHourly) saveCellGridHourlyData(errorStr, QString::fromStdString(id), row, col, firstTime, lastTime, meteoVariableList);
                    if (isDaily) saveCellGridDailyData(errorStr, QString::fromStdString(id), row, col, firstTime.date(), lastDate, meteoVariableList, meteoSettings);
                }
                else
                {
                    if (isHourly) saveCellGridHourlyDataFF(errorStr, QString::fromStdString(id), row, col, firstTime, lastTime);
                    if (isDaily) saveCellGridDailyDataFF(errorStr, QString::fromStdString(id), row, col, firstTime.date(), lastDate, meteoSettings);
                }
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveGridHourlyData(QString &errorStr, QDateTime firstDate, QDateTime lastDate, QList<meteoVariable> meteoVariableList)
{
    std::string id;

    for (int row = 0; row < gridStructure().header().nrRows; row++)
    {
        for (int col = 0; col < gridStructure().header().nrCols; col++)
        {
            if (meteoGrid()->getMeteoPointActiveId(row, col, id))
            {
                if (!gridStructure().isFixedFields())
                {
                    saveCellGridHourlyData(errorStr, QString::fromStdString(id), row, col, firstDate, lastDate, meteoVariableList);
                }
                else
                {
                    saveCellGridHourlyDataFF(errorStr, QString::fromStdString(id), row, col, firstDate, lastDate);
                }
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveGridDailyData(QString &errorStr, const QDateTime &firstDate,
                                                 const QDateTime &lastDate, QList<meteoVariable> meteoVariableList,
                                                 Crit3DMeteoSettings *meteoSettings)
{
    std::string id;

    for (int row = 0; row < gridStructure().header().nrRows; row++)
    {
        for (int col = 0; col < gridStructure().header().nrCols; col++)
        {
            if (meteoGrid()->getMeteoPointActiveId(row, col, id))
            {
                if (! gridStructure().isFixedFields())
                {
                    saveCellGridDailyData(errorStr, QString::fromStdString(id), row, col, firstDate.date(), lastDate.date(), meteoVariableList, meteoSettings);
                }
                else
                {
                    saveCellGridDailyDataFF(errorStr, QString::fromStdString(id), row, col, firstDate.date(), lastDate.date(), meteoSettings);
                }
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellGridHourlyData(QString &errorStr, QString meteoPointID, int row, int col,
                                                      QDateTime firstTime, QDateTime lastTime, QList<meteoVariable> meteoVariableList)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;


    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`%2` datetime, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(`%2`,VariableCode))").arg(tableH, _tableHourly.fieldTime);

    if(! qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("REPLACE INTO `%1` VALUES")).arg(tableH);

        foreach (meteoVariable meteoVar, meteoVariableList)
        {
            if (getVarFrequency(meteoVar) == hourly)
            {
                for (QDateTime myTime = firstTime; myTime <= lastTime; myTime = myTime.addSecs(3600))
                {
                    float value = meteoGrid()->getMeteoPoint(row,col).getMeteoPointValueH(getCrit3DDate(myTime.date()), myTime.time().hour(), myTime.time().minute(), meteoVar);
                    QString valueS = QString("'%1'").arg(value);
                    if (isEqual(value, NODATA)) valueS = "NULL";

                    int varCode = getHourlyVarCode(meteoVar);
                    statement += QString(" ('%1','%2',%3),").arg(myTime.toString("yyyy-MM-dd hh:mm")).arg(varCode).arg(valueS);
                }
            }
        }

        statement = statement.left(statement.length() - 1);

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellGridHourlyDataEnsemble(QString &errorStr, const QString &meteoPointID, int row, int col,
                                                              const QDateTime &firstTime, const QDateTime &lastTime, QList<meteoVariable> meteoVariableList, int memberNr)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;


    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`%2` datetime, VariableCode tinyint(3) UNSIGNED, Value float(6,1), "
                                "MemberNr int(11), PRIMARY KEY(`%2`,VariableCode,MemberNr))").arg(tableH, _tableHourly.fieldTime);

    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement = QString(("REPLACE INTO `%1` (%2, VariableCode, Value, MemberNr) VALUES ")).arg(tableH, _tableHourly.fieldTime);

        foreach (meteoVariable meteoVar, meteoVariableList)
        {
            if (getVarFrequency(meteoVar) == hourly)
            {
                for (QDateTime myTime = firstTime; myTime <= lastTime; myTime = myTime.addSecs(3600))
                {
                    float value = meteoGrid()->getMeteoPoint(row,col).getMeteoPointValueH(getCrit3DDate(myTime.date()), myTime.time().hour(), myTime.time().minute(), meteoVar);
                    QString valueStr = QString("'%1'").arg(value);

                    if (isEqual(value, NODATA))
                        valueStr = "NULL";

                    int varCode = getHourlyVarCode(meteoVar);
                    statement += QString(" ('%1','%2',%3,'%4'),").arg(myTime.toString("yyyy-MM-dd hh:mm")).arg(varCode).arg(valueStr).arg(memberNr);
                }
            }
        }

        statement = statement.left(statement.length() - 1);

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellGridHourlyDataFF(QString &errorStr, QString meteoPointID, int row, int col, QDateTime firstTime, QDateTime lastTime)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;
    QString tableFields;

    for (unsigned int i=0; i < _tableHourly.varcode.size(); i++)
    {
        QString var = _tableHourly.varcode[i].varPragaName;
        QString type = _mapHourlyMySqlVarType[getMeteoVar(var.toStdString())];
        QString varFieldItem = _tableHourly.varcode[i].varField;
        tableFields = tableFields  + ", " + varFieldItem.toLower() + " " + type;
    }

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` ").arg(tableH) + QString("(`%1` datetime ").arg(_tableHourly.fieldTime) + tableFields + QString(", PRIMARY KEY(`%1`))").arg(_tableHourly.fieldTime);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement =  QString(("REPLACE INTO `%1` VALUES")).arg(tableH);

        for (QDateTime myTime = firstTime; myTime <= lastTime; myTime = myTime.addSecs(3600))
        {
            statement += QString(" ('%1',").arg(myTime.toString("yyyy-MM-dd hh:mm"));
            for (unsigned int j = 0; j < _tableHourly.varcode.size(); j++)
            {
                float value = meteoGrid()->getMeteoPoint(row,col).getMeteoPointValueH(getCrit3DDate(myTime.date()),
                                            myTime.time().hour(), myTime.time().minute(),
                                            getHourlyVarEnum(_tableHourly.varcode[j].varCode));
                QString valueS = QString("'%1'").arg(double(value));
                if (value == NODATA)
                    valueS = "NULL";

                statement += QString("%1,").arg(valueS);
            }
            statement = statement.left(statement.length() - 1);
            statement += QString("),");
        }
        statement = statement.left(statement.length() - 1);

        if(! qry.exec(statement))
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellCurrentGridHourly(QString& errorStr, const QString &meteoPointID,
                                                         const QDateTime &dateTime, int varCode, float value)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`%2` datetime, VariableCode tinyint(3) UNSIGNED, Value float(6,1), PRIMARY KEY(`%2`,VariableCode))")
                                .arg(tableH, _tableHourly.fieldTime);
    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        QString valueStr = QString("'%1'").arg(value);
        if (value == NODATA)
        {
            valueStr = "NULL";
        }

        statement = QString("REPLACE INTO `%1` VALUES ('%2','%3',%4)")
                        .arg(tableH, dateTime.toString("yyyy-MM-dd hh:mm")).arg(varCode).arg(valueStr);

        if( !qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveCellCurrentGridHourlyFF(QString &errorStr, const QString &meteoPointID, const QDateTime &dateTime,
                                                           const QString &varPragaName, float value)
{
    QSqlQuery qry(_db);
    QString tableH = _tableHourly.prefix + meteoPointID + _tableHourly.postFix;

    QString tableFields;
    QString varField;

    for (unsigned int i=0; i < _tableHourly.varcode.size(); i++)
    {
        QString var = _tableHourly.varcode[i].varPragaName;
        if (var == varPragaName)
        {
            varField = _tableHourly.varcode[i].varField;
        }
        QString varFieldItem = _tableHourly.varcode[i].varField;
        QString type = _mapHourlyMySqlVarType[getMeteoVar(var.toStdString())];
        tableFields = tableFields  + ", " + varFieldItem.toLower() + " " + type;
    }

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` ").arg(tableH)
                        + QString("(`%1` datetime ").arg(_tableHourly.fieldTime)
                        + tableFields + QString(", PRIMARY KEY(`%1`))").arg(_tableHourly.fieldTime);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        QString valueS = QString("'%1'").arg(value);
        if (value == NODATA)
            valueS = "NULL";

        statement = QString("INSERT INTO `%1` (`%2`, `%3`) VALUES ('%4',%5) ON DUPLICATE KEY UPDATE `%3` = %5")
                        .arg(tableH, _tableHourly.fieldTime, varField.toLower(), dateTime.toString("yyyy-MM-dd hh:mm"), valueS);

        if( !qry.exec(statement) )
        {
            errorStr= qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::isDaily()
{
    if ( ! _firstDailyDate.isValid() || _firstDailyDate.year() == 1800
        || ! _lastDailyDate.isValid() || _lastDailyDate.year() == 1800 )
    {
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::isHourly()
{
    if ( ! _firstHourlyDate.isValid() || _firstHourlyDate.year() == 1800
        || ! _lastHourlyDate.isValid() || _lastHourlyDate.year() == 1800 )
    {
        return false;
    }

    return true;
}

bool Crit3DMeteoGridDbHandler::isMonthly()
{
    if ( ! _firstMonthlyDate.isValid() || _firstMonthlyDate.year() == 1800
        || ! _lastMonthlyDate.isValid() || _lastMonthlyDate.year() == 1800 )
    {
        return false;
    }

    return true;
}


QDate Crit3DMeteoGridDbHandler::getFirstDailyDate() const
{
    if (_firstDailyDate.year() == 1800)
    {
        return QDate(); // return null date
    }
    return _firstDailyDate;
}


QDate Crit3DMeteoGridDbHandler::getLastDailyDate() const
{
    if (_lastDailyDate.year() == 1800)
    {
        return QDate(); // return null date
    }
    return _lastDailyDate;
}


QDate Crit3DMeteoGridDbHandler::getFirstHourlyDate() const
{
    if (_firstHourlyDate.year() == 1800)
    {
        return QDate(); // return null date
    }
    return _firstHourlyDate;
}


QDate Crit3DMeteoGridDbHandler::getLastHourlyDate() const
{
    if (_lastHourlyDate.year() == 1800)
    {
        return QDate(); // return null date
    }
    return _lastHourlyDate;
}


QDate Crit3DMeteoGridDbHandler::getFirstMonthlyDate() const
{
    if (_firstMonthlyDate.year() == 1800)
    {
        return QDate(); // return null date
    }
    return _firstMonthlyDate;
}


QDate Crit3DMeteoGridDbHandler::getLastMonthlyDate() const
{
    if (_lastMonthlyDate.year() == 1800)
    {
        return QDate(); // return null date
    }
    return _lastMonthlyDate;
}


bool Crit3DMeteoGridDbHandler::idDailyList(QString &errorStr, QList<QString> &idMeteoList)
{
    QSqlQuery qry(_db);

    QString statement = QString("SHOW TABLES LIKE '%1%%2'").arg(_tableDaily.prefix, _tableDaily.postFix);
    if(! qry.exec(statement))
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        while( qry.next() )
        {
            QString tableName = qry.value(0).toString();
            if (! _tableDaily.prefix.isEmpty())
            {
                tableName.remove(0, _tableDaily.prefix.size());
            }
            if (! _tableDaily.postFix.isEmpty())
            {
                tableName.remove(tableName.size()-_tableDaily.postFix.size(),_tableDaily.postFix.size());
            }
            idMeteoList.append(tableName);
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::getYearList(QString &errorStr, QString meteoPoint, QList<QString>* yearList)
{
    QSqlQuery qry(_db);
    QString tableD = _tableDaily.prefix + meteoPoint + _tableDaily.postFix;

    QString statement = QString("SELECT DISTINCT DATE_FORMAT(`%1`,'%Y') as Year FROM `%2` ORDER BY Year").arg(_tableDaily.fieldTime, tableD);
    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        QString year;
        while (qry.next())
        {
            getValue(qry.value("Year"), &year);
            if (year != "" && !yearList->contains(year))
            {
                yearList->append(year);
            }
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveLogProcedures(QString &errorStr, QString nameProc, QDate date)
{
    QSqlQuery qry(_db);
    QString table = "log_procedures";

    QString statement = QString("CREATE TABLE IF NOT EXISTS `%1` "
                                "(`nameProc` varchar(64) NOT NULL PRIMARY KEY, `lastDate` date)").arg(table);

    if( !qry.exec(statement) )
    {
        errorStr = qry.lastError().text();
        return false;
    }
    else
    {
        statement = QString("REPLACE INTO `%1` VALUES ('%2','%3')").arg(table, nameProc, date.toString("yyyy-MM-dd"));

        if( !qry.exec(statement) )
        {
            errorStr = qry.lastError().text();
            return false;
        }
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::saveDailyDataCsv(const QString &csvFileName, const QList<meteoVariable> &variableList,
                                                const QDate &firstDate, const QDate &lastDate,
                                                unsigned row, unsigned col, QString &errorStr)
{
    // create csv file
    QFile outputFile(csvFileName);
    bool isOk = outputFile.open(QIODevice::WriteOnly | QFile::Truncate);
    if (! isOk)
    {
        errorStr = "Open CSV failed: " + csvFileName;
        return false;
    }

    // write header
    QTextStream outStream(&outputFile);
    outStream << "Date";
    for (int i = 0; i < variableList.size(); i++)
    {
        if (variableList[i] != noMeteoVar)
        {
            std::string varName = getMeteoVarName(variableList[i]);
            std::string unit = getUnitFromVariable(variableList[i]);
            QString VarString = QString::fromStdString(varName + " (" + unit + ")");
            outStream << "," + VarString;
        }
    }
    outStream << "\n";

    // write data
    QDate currentDate = firstDate;
    while (currentDate <= lastDate)
    {
        outStream << currentDate.toString("yyyy-MM-dd");

        for (int i = 0; i < variableList.size(); i++)
        {
            if (variableList[i] != noMeteoVar)
            {
                float value = _meteoGrid->meteoPointPointer(row, col)->getMeteoPointValueD(getCrit3DDate(currentDate), variableList[i]);
                QString valueString = "";
                if (value != NODATA)
                    valueString = QString::number(value);

                outStream << "," << valueString;
            }
        }
        outStream << "\n";

        currentDate = currentDate.addDays(1);
    }

    outputFile.close();
    return true;
}


bool Crit3DMeteoGridDbHandler::saveHourlyDataCsv(const QString &csvFileName, const QList<meteoVariable> &variableList,
                                                const QDate &firstDate, const QDate &lastDate,
                                                unsigned row, unsigned col, QString &errorStr)
{
    // create csv file
    QFile outputFile(csvFileName);
    bool isOk = outputFile.open(QIODevice::WriteOnly | QFile::Truncate);
    if (! isOk)
    {
        errorStr = "Open CSV failed: " + csvFileName;
        return false;
    }

    // write header
    QTextStream outStream(&outputFile);
    outStream << "Date" << "," << "Hour";
    for (int i = 0; i < variableList.size(); i++)
    {
        if (variableList[i] != noMeteoVar)
        {
            std::string varName = getMeteoVarName(variableList[i]);
            std::string unit = getUnitFromVariable(variableList[i]);
            QString VarString = QString::fromStdString(varName + " (" + unit + ")");
            outStream << "," + VarString;
        }
    }
    outStream << "\n";

    // write data
    QDate currentDate = firstDate;
    while (currentDate < lastDate)
    {
        for (int myHour = 1; myHour < 25; myHour++)
        {
            outStream << currentDate.toString("yyyy-MM-dd");
            QString hourString = QString::number(myHour);
            hourString = hourString.rightJustified(2, QChar('0'));
            outStream << "," << hourString;

            for (int i = 0; i < variableList.size(); i++)
            {
                if (variableList[i] != noMeteoVar)
                {
                    float value = _meteoGrid->meteoPointPointer(row, col)->getMeteoPointValueH(getCrit3DDate(currentDate), myHour, 0, variableList[i]);
                    QString valueString = "";
                    if (value != NODATA)
                        valueString = QString::number(value);

                    outStream << "," << valueString;
                }
            }

            outStream << "\n";
        }
        currentDate = currentDate.addDays(1);
    }

    outputFile.close();
    return true;
}



/*!
 * \brief ExportDailyDataCsv
 * export gridded daily meteo data to csv files
 * \param variableList      list of meteo variables
 * \param idListFileName    text file of cells id list by columns - default (empty): ALL cells
 * \param outputPath        path for output files
 * \return true on success, false otherwise
 */
bool Crit3DMeteoGridDbHandler::exportDailyDataCsv(const QList<meteoVariable> &variableList, const QDate &firstDate,
                                                  const QDate &lastDate, const QString &idListFileName,
                                                  QString &outputPath, QString &errorStr)
{
    errorStr = "";

    // check output path
    if (outputPath == "")
    {
        errorStr = "Missing output path.";
        return false;
    }

    QDir outDir(outputPath);
    // make directory
    if (! outDir.exists())
    {
        if (! outDir.mkpath(outputPath))
        {
            errorStr = "Wrong output path, unable to create directory: " + outputPath;
            return false;
        }
    }
    outputPath = outDir.absolutePath();

    bool isList = (! idListFileName.isEmpty());
    QList<QString> idList;
    if (isList)
    {
        if (! QFile::exists(idListFileName))
        {
            errorStr = "The ID list does not exist: " + idListFileName;
            return false;
        }

        idList = readListSingleColumn(idListFileName, errorStr);
        if (errorStr != "")
            return false;

        if (idList.size() == 0)
        {
            errorStr = "The ID list is empty: " + idListFileName;
            return false;
        }
    }

    int nrValidCells = 0;
    for (int row = 0; row < gridStructure().header().nrRows; row++)
    {
        for (int col = 0; col < gridStructure().header().nrCols; col++)
        {
            QString id = QString::fromStdString(meteoGrid()->meteoPoints()[row][col]->id);
            if (idList.contains(id) || (! isList && meteoGrid()->meteoPoints()[row][col]->active))
            {
                // read data
                if (gridStructure().isEnsemble())
                {
                    for (int i = 1; i <= gridStructure().nrMembers(); i++)
                    {
                        if (loadGridDailyDataEnsemble(errorStr, id, i, firstDate, lastDate))
                        {
                            QString csvFileName = outputPath + "/" + id + "_" + QString::number(i) + ".csv";

                            if (saveDailyDataCsv(csvFileName, variableList, firstDate, lastDate, row, col, errorStr))
                            {
                                nrValidCells++;
                            }
                            else
                            {
                                std::cout << errorStr.toStdString();
                            }
                        }
                        else
                        {
                            std::cout << errorStr.toStdString();
                        }
                    }
                }
                else
                {
                    bool isOk;
                    if (gridStructure().isFixedFields())
                    {
                        isOk = loadGridDailyDataFixedFields(errorStr, id, firstDate, lastDate);
                    }
                    else
                    {
                        isOk = loadGridDailyData(errorStr, id, firstDate, lastDate);
                    }

                    if (isOk)
                    {
                        nrValidCells++;
                    }
                    else
                    {
                        std::cout << "Error in reading cell id: " << id.toStdString() << "\n";
                        continue;
                    }

                    QString csvFileName = outputPath + "/" + id + ".csv";
                    if (! saveDailyDataCsv(csvFileName, variableList, firstDate, lastDate, row, col, errorStr))
                    {
                        std::cout << errorStr.toStdString();
                    }
                }
            }
        }
    }

    if (nrValidCells == 0)
    {
        errorStr = "No valid cell.";
        return false;
    }

    return true;
}





/*!
 * \brief ExportHourlyDataCsv
 * export gridded Hourly meteo data to csv files
 * \param variableList      list of meteo variables
 * \param idListFileName    text file of cells id list by columns - default (empty): ALL cells
 * \param outputPath        path for output files
 * \return true on success, false otherwise
 */
bool Crit3DMeteoGridDbHandler::exportHourlyDataCsv(const QList<meteoVariable> &variableList, const QDate &firstDate,
                                                  const QDate &lastDate, const QString &idListFileName,
                                                  QString &outputPath, QString &errorStr)
{
    errorStr = "";

    // check output path
    if (outputPath == "")
    {
        errorStr = "Missing output path.";
        return false;
    }

    QDir outDir(outputPath);
    // make directory
    if (! outDir.exists())
    {
        if (! outDir.mkpath(outputPath))
        {
            errorStr = "Wrong output path, unable to create directory: " + outputPath;
            return false;
        }
    }
    outputPath = outDir.absolutePath();

    bool isList = (! idListFileName.isEmpty());
    QList<QString> idList;
    if (isList)
    {
        if (! QFile::exists(idListFileName))
        {
            errorStr = "The ID list does not exist: " + idListFileName;
            return false;
        }

        idList = readListSingleColumn(idListFileName, errorStr);
        if (errorStr != "")
            return false;

        if (idList.size() == 0)
        {
            errorStr = "The ID list is empty: " + idListFileName;
            return false;
        }
    }

    QDateTime firstDateTime(firstDate, QTime(1,0,0), Qt::UTC);
    QDateTime lastDateTime(lastDate, QTime(0,0,0), Qt::UTC);

    int nrValidCells = 0;
    for (int row = 0; row < gridStructure().header().nrRows; row++)
    {
        for (int col = 0; col < gridStructure().header().nrCols; col++)
        {
            QString id = QString::fromStdString(meteoGrid()->meteoPoints()[row][col]->id);
            if (idList.contains(id) || (! isList && meteoGrid()->meteoPoints()[row][col]->active))
            {
                // read data
                if (gridStructure().isEnsemble())
                {
                    for (int i = 1; i <= gridStructure().nrMembers(); i++)
                    {
                        if (loadGridHourlyDataEnsemble(errorStr, id, i, firstDateTime, lastDateTime))
                        {
                            QString csvFileName = outputPath + "/" + id + "_" + QString::number(i) + ".csv";

                            if (saveHourlyDataCsv(csvFileName, variableList, firstDate, lastDate, row, col, errorStr))
                            {
                                nrValidCells++;
                            }
                            else
                            {
                                std::cout << errorStr.toStdString();
                            }
                        }
                        else
                        {
                            std::cout << errorStr.toStdString();
                        }
                    }
                }
                else
                {
                    bool isOk;
                    if (gridStructure().isFixedFields())
                    {
                        isOk = loadGridHourlyDataFixedFields(errorStr, id, firstDateTime, lastDateTime);
                    }
                    else
                    {


                        isOk = loadGridHourlyData(db(), id, firstDateTime, lastDateTime, errorStr);

                    }

                    if (isOk)
                    {
                        nrValidCells++;
                    }
                    else
                    {
                        std::cout << "Error in reading cell id: " << id.toStdString() << "\n";
                        continue;
                    }

                    QString csvFileName = outputPath + "/" + id + ".csv";
                    if (! saveHourlyDataCsv(csvFileName, variableList, firstDate, lastDate, row, col, errorStr))
                    {
                        std::cout << errorStr.toStdString();
                    }
                }
            }
        }
    }

    if (nrValidCells == 0)
    {
        errorStr = "No valid cell.";
        return false;
    }

    return true;
}


bool Crit3DMeteoGridDbHandler::MeteoGridToRasterFlt(double cellSize, const gis::Crit3DGisSettings& gisSettings, gis::Crit3DRasterGrid& myGrid)
{
    if (! gridStructure().isUTM())
    {
        // lat/lon grid
        gis::Crit3DLatLonHeader latlonHeader = gridStructure().header();
        gis::getUtmExtentsFromLatLonHeader(gisSettings, cellSize, myGrid.header, latlonHeader);
        if (! myGrid.initializeGrid(myGrid.header.flag))
            return false;

        double utmx, utmy, lat, lon;
        int dataGridRow, dataGridCol;
        float myValue;

        for (int row = 0; row < myGrid.header.nrRows; row++)
        {
            for (int col = 0; col < myGrid.header.nrCols; col++)
            {
                myGrid.getXY(row, col, utmx, utmy);
                gis::getLatLonFromUtm(gisSettings, utmx, utmy, &lat, &lon);
                gis::getRowColFromLonLat_zeroSouth(latlonHeader, lon, lat, &dataGridRow, &dataGridCol);
                if (dataGridRow < 0 || dataGridRow >= latlonHeader.nrRows || dataGridCol < 0 || dataGridCol >= latlonHeader.nrCols)
                {
                    myValue = NODATA;
                }
                else
                {
                    myValue = meteoGrid()->dataMeteoGrid.value[latlonHeader.nrRows-1-dataGridRow][dataGridCol];
                }
                if (myValue != NO_ACTIVE && myValue != NODATA)
                {
                    myGrid.value[row][col] = myValue;
                }
            }
        }
    }
    else
    {
        myGrid.copyGrid(meteoGrid()->dataMeteoGrid);
    }

    return true;
}

