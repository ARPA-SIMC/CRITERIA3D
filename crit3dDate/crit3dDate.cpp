/*!
    \name crit3dDate.cpp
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


#ifndef NODATA
    #define NODATA -9999
#endif

constexpr int daysInMonth[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
constexpr int doyMonth[13] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365};
constexpr int doyMonthLeap[13] = {0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366};


// index: 1 - 12
int getDaysInMonth(int month, int year)
{
    if ((month < 1) || (month > 12))
        return NODATA;

    if(month == 2 && isLeapYear(year))
    {
        return 29;
    }
    else
    {
        return daysInMonth[month-1];
    }
}


// reads between minDigits and maxDigits decimal digits and advances p; returns false otherwise
static bool parseDigits(const char*& p, const char* end, int minDigits, int maxDigits, int &value)
{
    int nrDigits = 0;
    int result = 0;
    while (p < end && nrDigits < maxDigits && *p >= '0' && *p <= '9')
    {
        result = result * 10 + (*p - '0');
        ++p;
        ++nrDigits;
    }

    if (nrDigits < minDigits)
        return false;

    value = result;
    return true;
}


// The string must be in ISO 8601 format (YYYY-MM-DD), month and day can have one digit (2024-1-5).
// Anything after the date is ignored only if it starts with 'T' or ' ' (date-time string).
// If the string is not a valid date (format, month, day) the date is set to null date.
Crit3DDate::Crit3DDate(const std::string &myDate)
{
    // initialize to null date
    day = month = year = 0;

    const char* p = myDate.c_str();
    const char* end = p + myDate.size();

    bool isNegative = false;
    if (p < end && *p == '-')
    {
        isNegative = true;
        ++p;
    }

    int myYear, myMonth, myDay;
    if (! parseDigits(p, end, 1, 6, myYear) || p == end || *p != '-')
        return;
    ++p;

    if (! parseDigits(p, end, 1, 2, myMonth) || p == end || *p != '-')
        return;
    ++p;

    if (! parseDigits(p, end, 1, 2, myDay))
        return;

    if (p < end && *p != 'T' && *p != ' ')
        return;

    if (isNegative)
        myYear = -myYear;

    if ((myMonth < 1) || myMonth > 12 || myDay < 1 || myDay > getDaysInMonth(myMonth, myYear))
        return;

    day = myDay;
    month = myMonth;
    year = myYear;
}


Crit3DDate& operator ++ (Crit3DDate& myDate)
{
    if (myDate.day >= 1 && (myDate.day < 28 || myDate.day < getDaysInMonth(myDate.month, myDate.year)))
    {
        ++myDate.day;
    }
    else
    {
        if (myDate.month < 12)
        {
            ++myDate.month;
        }
        else
        {
            if (++myDate.year == 0)
                myDate.year = 1;
            myDate.month = 1;
        }
        myDate.day = 1;
    }

    return myDate;
}


Crit3DDate& operator -- (Crit3DDate& myDate)
{
    if (myDate.day > 1)
    {
        --myDate.day;
    }
    else
    {
        if (myDate.month > 1)
        {
            --myDate.month;
        }
        else
        {
            if (--myDate.year == 0)
                myDate.year = -1;
            myDate.month = 12;
        }
        myDate.day = getDaysInMonth(myDate.month, myDate.year);
    }

    return myDate;
}


Crit3DDate Crit3DDate::addDays(int64_t offset) const
{
    if (offset == 0) return (*this);

    // fast path for +1 / -1 day on valid dates with year > 1 (no year 0 crossing).
    // Other dates (invalid, negative years) are handled by the julian day.
    if ( (offset == 1 || offset == -1) && year > 1 && month >= 1 && month <= 12
        && day >= 1 && (day <= 28 || day <= getDaysInMonth(month, year)) )
    {
        Crit3DDate newDate(*this);
        if (offset == 1)
            ++newDate;
        else
            --newDate;

        return newDate;
    }

    const int64_t julianDay = getJulianDay(day, month, year);
    return getDateFromJulianDay(julianDay + offset);
}


int64_t Crit3DDate::daysTo(const Crit3DDate& newDate) const
{
    const int64_t j1 = getJulianDay(this->day, this->month, this->year);
    const int64_t j2 = getJulianDay(newDate.day, newDate.month, newDate.year);
    return j2-j1;
}


// NOTE: doyOffset is 0-based here (doyOffset = 0 -> 1 January), unlike getDateFromDoy (1-based).
Crit3DDate getDateFromDoyGeneric(int year, int doyOffset)
{
    Crit3DDate firstJan = Crit3DDate(1, 1, year);
    return firstJan.addDays(doyOffset);
}


Crit3DDate getDateFromDoy(int year, int doy)
{
    if ((doy < 1) || doy > 366)
        return NO_DATE;

    const bool leap = isLeapYear(year);
    if (! leap && doy == 366)
        return {31, 12, year};

    const int* table = leap ? doyMonthLeap : doyMonth;
    int month = ((doy - 1) >> 5) + 1;
    if (month < 12 && doy > table[month])
        ++month;

    const int day = doy - table[month - 1];

    return {day, month, year};
}


bool isLeapYear(int year)
{
    // No year 0 in Gregorian calendar, so -1, -5, -9 etc are leap years
    year += (year < 1);

    if (year % 4 != 0)
        return false;
    if (year % 100 != 0)
        return true;

    return (year % 400 == 0);
}


int getDoyFromDate(const Crit3DDate &myDate)
{
    if ((myDate.month < 1) || (myDate.month > 12))
        return NODATA;

    int doy = doyMonth[myDate.month-1] + myDate.day;

    if (myDate.month > 2 && isLeapYear(myDate.year))
            doy++;

    return doy;
}


int getMonthFromDoy(int doy, int year)
{
    if ((doy < 1) || doy > 366)
        return NODATA;

    const int* table = isLeapYear(year) ? doyMonthLeap : doyMonth;
    int month = ((doy - 1) >> 5) + 1;
    if (month < 12 && doy > table[month])
        ++month;

    return month;
}


static inline int64_t floordiv(int64_t a, int64_t b)
{
    int64_t q = a / b;
    int64_t r = a % b;

    if (r != 0 && ((r > 0) != (b > 0)))
        --q;

    return q;
}


int64_t getJulianDay(int day, int month, int year)
{
    // Adjust for no year 0
    if (year < 0)
        ++year;

    /*
     * Math from The Calendar FAQ at http://www.tondering.dk/claus/cal/julperiod.php
     * This formula is correct for all julian days, when using mathematical integer
     * division (round to negative infinity), not c++11 integer division (round to zero)
     */
    const int64_t a = floordiv(14 - month, 12);
    const int64_t y = int64_t(year) + 4800 - a;
    const int64_t m = int64_t(month) + 12 * a - 3;
    return day + floordiv(153 * m + 2, 5) + 365 * y + floordiv(y, 4) - floordiv(y, 100) + floordiv(y, 400) - 32045;
}


Crit3DDate getDateFromJulianDay(int64_t julianDay)
{
    /*
     * Math from The Calendar FAQ at http://www.tondering.dk/claus/cal/julperiod.php
     * This formula is correct for all julian days, when using mathematical integer
     * division (round to negative infinity), not c++11 integer division (round to zero)
     */

    const int64_t a = julianDay + 32044;
    const int64_t b = floordiv(4 * a + 3, 146097);
    const int64_t c = a - floordiv(146097 * b, 4);  // sempre in [0, 36524]

    const int64_t d = (4 * c + 3) / 1461;
    const int64_t e = c - (1461 * d) / 4;
    const int64_t m = (5 * e + 2) / 153;
    const int64_t day = e - (153 * m + 2) / 5 + 1;
    const int64_t month = m + 3 - 12 * (m / 10);
    int64_t year = 100 * b + d - 4800 + (m / 10);

    // Adjust for no year 0
    if (year <= 0)
        --year ;

    return { int(day), int(month), int(year) };
}


std::string Crit3DDate::toISOString() const
{
    char myStr[32];
    snprintf(myStr, sizeof(myStr), "%d-%02d-%02d", this->year, this->month, this->day);

    return std::string(myStr);
}


std::string Crit3DDate::toString() const
{
    char myStr[32];
    snprintf(myStr, sizeof(myStr), "%d%02d%02d", this->year, this->month, this->day);

    return std::string(myStr);
}
