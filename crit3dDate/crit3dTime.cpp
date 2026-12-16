/*!
    \name crit3dTime.cpp
    \copyright (C) 2016 Fausto Tomei, Gabriele Antolini, Antonio Volta,
                        Alberto Pistocchi, Marco Bittelli, Laura Costantini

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

    contacts:
    ftomei@arpae.it
    gantolini@arpae.it
*/

#include <cstdio>
#include "crit3dDate.h"


static inline bool isDigit(char c)
{
    return c >= '0' && c <= '9';
}

// reads two digits; returns false if they are not both digits
static inline bool parseTwoDigits(const char* str, int &value)
{
    if (! isDigit(str[0]) || ! isDigit(str[1]))
        return false;

    value = (str[0] - '0') * 10 + (str[1] - '0');
    return true;
}

static inline bool isValidDateTime(int year, int month, int day, int hour, int minutes, int seconds)
{
    if ( month > 12 || month < 1 )
        return false;

    if (day < 1 || day > getDaysInMonth(month, year))
        return false;

    return (hour >= 0 && hour <= 23 && minutes >= 0 && minutes <= 59 && seconds >= 0 && seconds <= 59);
}


bool Crit3DTime::setFromISOString_fast(const std::string &dateTimeStr)
{
    // Una stringa ISO valida fino ai minuti richiede almeno 16 caratteri: "YYYY-MM-DDTHH:MM"
    if (dateTimeStr.size() < 16)
        return false;

    const char* str = dateTimeStr.data();

    // controllo rapido sulla validità del formato fisso
    if (str[4] != '-' || str[7] != '-')
        return false;

    // Parsing su variabili locali: l'oggetto viene modificato solo se la stringa è valida
    int yearHigh, yearLow, month, day, hour, minutes;

    if (! parseTwoDigits(str, yearHigh) || ! parseTwoDigits(str + 2, yearLow)
        || ! parseTwoDigits(str + 5, month) || ! parseTwoDigits(str + 8, day))
        return false;

    const int year = yearHigh * 100 + yearLow;

    // Il carattere in posizione 10 è il separatore ('T' o ' '), lo ignoriamo direttamente

    // Parsing orario (ore e minuti sono garantiti se size >= 16)
    if (! parseTwoDigits(str + 11, hour) || ! parseTwoDigits(str + 14, minutes))
        return false;

    // Controllo se i secondi sono presenti ("YYYY-MM-DDTHH:MM:SS")
    int seconds = 0;
    if (dateTimeStr.size() >= 19 && str[16] == ':')
    {
        if (! parseTwoDigits(str + 17, seconds))
            return false;
    }

    if (! isValidDateTime(year, month, day, hour, minutes, seconds))
        return false;

    date = Crit3DDate(day, month, year);
    time = hour * HOUR_SECONDS + minutes * 60 + seconds;

    return true;
}


bool Crit3DTime::setFromISOString(const std::string &dateTimeStr)
{
    if (setFromISOString_fast(dateTimeStr))
        return true;

    // Una stringa ISO valida fino ai minuti richiede almeno 16 caratteri: "YYYY-MM-DDTHH:MM"
    if (dateTimeStr.size() < 16)
        return false;

    int year = 0, month = 0, day = 0;
    int hour = 0, minutes = 0, seconds = 0;

    int result;
    if (dateTimeStr.at(10) == 'T')
    {
        // MYSQL format: yyyy-MM-ddThh:mm:ss:00
        result = sscanf(dateTimeStr.data(), "%04d-%02d-%02dT%02d:%02d:%02d", &year, &month, &day, &hour, &minutes, &seconds);
    }
    else
    {
        // ISO 8601: yyyy-MM-dd hh:mm:ss
        result = sscanf(dateTimeStr.data(), "%04d-%02d-%02d %02d:%02d:%02d", &year, &month, &day, &hour, &minutes, &seconds);
    }

    // year, month, day, hour and minutes are required (size >= 16)
    if (result < 5 || ! isValidDateTime(year, month, day, hour, minutes, seconds))
        return false;

    date = Crit3DDate(day, month, year);
    time = hour * HOUR_SECONDS + minutes * 60 + seconds;

    return true;
}


Crit3DTime Crit3DTime::addSeconds(int64_t mySeconds) const
{
    Crit3DTime newDateTime = *this;

    const int64_t total = newDateTime.time + mySeconds;
    int64_t dayShift = total / DAY_SECONDS;
    int64_t remain = total % DAY_SECONDS;
    if (remain < 0)
    {
        remain += DAY_SECONDS;
        --dayShift;
    }

    newDateTime.time = int(remain);

    if (dayShift != 0)
        newDateTime.date = newDateTime.date.addDays(dayShift);

    return newDateTime;
}


// ignora i minuti
int64_t Crit3DTime::hourTo(const Crit3DTime &newTime) const
{
    const int64_t nrDays = date.daysTo(newTime.date);
    int nrHours = newTime.getHour() - this->getHour();
    return nrDays * 24 + nrHours;
}

std::string Crit3DTime::toISOString() const
{
    char myStr[64];
    snprintf(myStr, sizeof(myStr), "%d-%02d-%02d %02d:%02d", this->date.year, this->date.month, this->date.day,
             this->getHour(), this->getMinutes());

    return std::string(myStr);
}

std::string Crit3DTime::toString() const
{
    char myStr[64];
    snprintf(myStr, sizeof(myStr), "%d%02d%02dT%02d%02d",
             date.year, date.month, date.day, getHour(), getMinutes());
    return std::string(myStr);
}
