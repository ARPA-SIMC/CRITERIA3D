#ifndef CRIT3DDATE_H
#define CRIT3DDATE_H

#include <string>
#include <cstdint>

#ifndef HOUR_SECONDS
    #define HOUR_SECONDS 3600
#endif

#ifndef DAY_SECONDS
    #define DAY_SECONDS 86400
#endif


// ---------------------------------------------------------------------------
// Crit3DDate: proleptic Gregorian calendar date, without year 0 (1 BC = -1)
// null date: 0/0/0
// ---------------------------------------------------------------------------
class Crit3DDate
{
public:
    int day;
    int month;
    int year;

    constexpr Crit3DDate() : day(0), month(0), year(0) {}

    constexpr Crit3DDate(int myDay, int myMonth, int myYear)
        : day(myDay), month(myMonth), year(myYear) {}

    // ISO 8601 (YYYY-MM-DD), invalid strings give the null date
    Crit3DDate(const std::string& myDate);

    constexpr void setDate(int myDay, int myMonth, int myYear)
    { day = myDay; month = myMonth; year = myYear; }

    constexpr bool isNullDate() const
    { return day == 0 && month == 0 && year == 0; }

    constexpr void setNullDate()
    { day = 0; month = 0; year = 0; }

    Crit3DDate addDays(int64_t offset) const;
    int64_t daysTo(const Crit3DDate& newDate) const;

    std::string toISOString() const;        // YYYY-MM-DD
    std::string toString() const;           // YYYYMMDD
};


// comparison (lexicographic on year, month, day)
constexpr bool operator == (const Crit3DDate& d1, const Crit3DDate& d2)
{
    return d1.year == d2.year && d1.month == d2.month && d1.day == d2.day;
}

constexpr bool operator < (const Crit3DDate& d1, const Crit3DDate& d2)
{
    if (d1.year != d2.year)
        return d1.year < d2.year;
    if (d1.month != d2.month)
        return d1.month < d2.month;
    return d1.day < d2.day;
}

constexpr bool operator != (const Crit3DDate& d1, const Crit3DDate& d2) { return !(d1 == d2); }
constexpr bool operator >  (const Crit3DDate& d1, const Crit3DDate& d2) { return d2 < d1; }
constexpr bool operator <= (const Crit3DDate& d1, const Crit3DDate& d2) { return !(d2 < d1); }
constexpr bool operator >= (const Crit3DDate& d1, const Crit3DDate& d2) { return !(d1 < d2); }

// prefix increment / decrement (one day)
Crit3DDate& operator ++ (Crit3DDate& myDate);
Crit3DDate& operator -- (Crit3DDate& myDate);


// ---------------------------------------------------------------------------
// Crit3DTime: date + seconds of the day [0, DAY_SECONDS)
// ---------------------------------------------------------------------------
class Crit3DTime
{
public:
    Crit3DDate date;
    int time;               // [s]

    constexpr Crit3DTime() : date(), time(0) {}

    // mySeconds out of [0, DAY_SECONDS) are normalized by shifting the date
    Crit3DTime(const Crit3DDate &myDate, int mySeconds)
        : date{myDate}, time{0}
    {
        if (mySeconds >= 0 && mySeconds < DAY_SECONDS)
            time = mySeconds;
        else
            *this = addSeconds(mySeconds);
    }

    Crit3DTime addSeconds(int64_t mySeconds) const;

    bool isEqual(const Crit3DTime& myTime) const;

    constexpr bool isNullTime() const
    { return date.isNullDate() && time == 0; }

    constexpr void setNullTime()
    { date.setNullDate(); time = 0; }

    // accepted formats: YYYY-MM-DDTHH:MM[:SS] or YYYY-MM-DD HH:MM[:SS]
    bool setFromISOString(const std::string &dateTimeStr);
    bool setFromISOString_fast(const std::string &dateTimeStr);

    constexpr int getHour() const       { return time / int(HOUR_SECONDS); }
    constexpr int getNearestHour() const  { return ((time + int(HOUR_SECONDS) / 2) / int(HOUR_SECONDS)) % 24; }
    constexpr int getMinutes() const      { return (time % int(HOUR_SECONDS)) / 60; }
    constexpr int getSeconds() const    { return time % 60; }

    // number of hours to newTime (minutes are ignored)
    int64_t hourTo(const Crit3DTime &newTime) const;

    std::string toISOString() const;        // YYYY-MM-DD HH:MM
    std::string toString() const;           // YYYYMMDDTHHMM
};


// comparison (lexicographic on date, time)
constexpr bool operator == (const Crit3DTime& t1, const Crit3DTime& t2)
{
    return t1.date == t2.date && t1.time == t2.time;
}

constexpr bool operator < (const Crit3DTime& t1, const Crit3DTime& t2)
{
    return t1.date < t2.date || (t1.date == t2.date && t1.time < t2.time);
}

constexpr bool operator != (const Crit3DTime& t1, const Crit3DTime& t2) { return !(t1 == t2); }
constexpr bool operator >  (const Crit3DTime& t1, const Crit3DTime& t2) { return t2 < t1; }
constexpr bool operator <= (const Crit3DTime& t1, const Crit3DTime& t2) { return !(t2 < t1); }
constexpr bool operator >= (const Crit3DTime& t1, const Crit3DTime& t2) { return !(t1 < t2); }

inline bool Crit3DTime::isEqual(const Crit3DTime& myTime) const
{
    return *this == myTime;
}


inline constexpr Crit3DDate NO_DATE{};
inline constexpr Crit3DTime NO_DATETIME{};


// ---------------------------------------------------------------------------
// calendar functions
// ---------------------------------------------------------------------------
bool isLeapYear(int year);
int getDaysInMonth(int month, int year);                // month: 1-12, NODATA if invalid

int getDoyFromDate(const Crit3DDate& myDate);           // doy: 1-366
int getMonthFromDoy(int doy, int year);

Crit3DDate getDateFromDoy(int year, int doy);           // doy is 1-based (1 = 1 January)
Crit3DDate getDateFromDoyGeneric(int year, int doyOffset);  // doyOffset is 0-based (0 = 1 January), may exceed the year

int64_t getJulianDay(int day, int month, int year);
Crit3DDate getDateFromJulianDay(int64_t julianDay);

inline Crit3DDate maxDate(const Crit3DDate& myDate1, const Crit3DDate& myDate2)
{
    return (myDate1 > myDate2) ? myDate1 : myDate2;
}

inline Crit3DDate minDate(const Crit3DDate& myDate1, const Crit3DDate& myDate2)
{
    return (myDate1 < myDate2) ? myDate1 : myDate2;
}

// number of days from firstDate to lastDate
inline int64_t daysTo(const Crit3DDate& firstDate, const Crit3DDate& lastDate)
{
    return firstDate.daysTo(lastDate);
}

inline int64_t difference(const Crit3DDate& firstDate, const Crit3DDate& lastDate)
{
    return firstDate.daysTo(lastDate);
}


#endif // CRIT3DDATE_H
