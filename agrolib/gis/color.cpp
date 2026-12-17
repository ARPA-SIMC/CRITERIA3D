/*!
    \copyright 2016 Fausto Tomei, Gabriele Antolini,
    Alberto Pistocchi, Marco Bittelli, Antonio Volta, Laura Costantini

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

#include <algorithm>
#include <random>
#include <cmath>

#include "commonConstants.h"
#include "basicMath.h"
#include "color.h"



Crit3DColor::Crit3DColor()
{
    red = 0;
    green = 0;
    blue = 0;
}

Crit3DColor::Crit3DColor(short myRed, short myGreen, short myBlue)
{
    red = myRed;
    green = myGreen;
    blue = myBlue;
}


Crit3DColorScale::Crit3DColorScale()
{
    _nrKeyColors = 1;
    _nrColors = 1;
    keyColor.resize(_nrKeyColors);
    color.resize(_nrColors);

    _minimum = NODATA;
    _maximum = NODATA;
    _isFixedRange = false;
    _isHideMinimum = false;
    _isTransparent = false;
    _isHideZero = false;

    _classification = classificationMethod::EqualInterval;
}


void Crit3DColorScale::initialize(unsigned int nrKeyColors, unsigned int nrColors)
{
    // at least one color: getColor() always has something to return
    _nrKeyColors = std::max(nrKeyColors, 1u);
    _nrColors = std::max(nrColors, 1u);

    keyColor.clear();
    keyColor.resize(_nrKeyColors);

    color.clear();
    color.resize(_nrColors);
}


bool Crit3DColorScale::setRange(double minimum, double maximum)
{
    if (maximum < minimum)
        return false;

    _minimum = minimum;
    _maximum = maximum;
    return true;
}


bool Crit3DColorScale::classify()
{
    if (_nrKeyColors == 0 || _nrColors == 0
        || keyColor.size() < _nrKeyColors || color.size() < _nrColors)
        return false;

    // single key color: uniform scale
    if (_nrKeyColors == 1 || _nrColors == 1)
    {
        std::fill(color.begin(), color.begin() + _nrColors, keyColor[0]);
        return true;
    }

    // TODO other classification
    if (_classification != classificationMethod::EqualInterval)
        return false;

    const unsigned int nrIntervals = _nrKeyColors - 1;
    const double scale = static_cast<double>(nrIntervals) / static_cast<double>(_nrColors - 1);

    for (unsigned int n = 0; n < _nrColors; ++n)
    {
        const double pos = n * scale;
        const unsigned int idx = std::min(static_cast<unsigned int>(std::floor(pos)), nrIntervals - 1);
        const double t = pos - static_cast<double>(idx);

        const auto& c0 = keyColor[idx];
        const auto& c1 = keyColor[idx + 1];

        color[n].red   = static_cast<short>(std::lround(c0.red   + t * (c1.red   - c0.red)));
        color[n].green = static_cast<short>(std::lround(c0.green + t * (c1.green - c0.green)));
        color[n].blue  = static_cast<short>(std::lround(c0.blue  + t * (c1.blue  - c0.blue)));
    }

    // the last color is always the last key color
    color[_nrColors - 1] = keyColor[_nrKeyColors - 1];
    return true;
}


Crit3DColor* Crit3DColorScale::getColor(double value)
{
    unsigned int index = getColorIndex(value);
    return &color[index];
}


unsigned int Crit3DColorScale::getColorIndex(double value) const
{
    if (std::isnan(value))
        return 0;

    if (_nrColors == 0)
        return 0;

    if (_nrColors == 1 || _maximum <= _minimum)
        return 0;

    if (value <= _minimum)
        return 0;

    if (value >= _maximum)
        return _nrColors - 1;

    if (_classification == classificationMethod::EqualInterval)
    {
        unsigned int idx = static_cast<unsigned int>(_nrColors *
                            (value - _minimum) / (_maximum - _minimum));
        if (idx >= _nrColors)
            idx = _nrColors - 1;
        return idx;
    }
    else
    {
        // todo other classificationMethod
        return 0;
    }
}


bool setRandomColors(Crit3DColorScale& myScale, int nrColors)
{
    if (nrColors < 1)
        return false;

    myScale.initialize(nrColors, nrColors);

    constexpr double goldenRatio = 0.618033988749895;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> startDist(0.0, 1.0);

    double hue = startDist(gen);

    for (size_t i = 0; i < myScale.keyColor.size(); ++i)
    {
        hue += goldenRatio;
        hue -= std::floor(hue);

        // HSV -> RGB
        constexpr double s = 0.90;
        constexpr double v = 0.95;

        const double h = hue * 6.0;
        const int sector = static_cast<int>(std::floor(h));
        const double f = h - sector;

        const double p = v * (1.0 - s);
        const double q = v * (1.0 - s * f);
        const double t = v * (1.0 - s * (1.0 - f));

        double r, g, b;

        switch (sector % 6)
        {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        default:r = v; g = p; b = q; break;
        }

        myScale.keyColor[i] = Crit3DColor(
            static_cast<int>(255.0 * r),
            static_cast<int>(255.0 * g),
            static_cast<int>(255.0 * b));
    }

    return myScale.classify();
}


bool setDefaultScale(Crit3DColorScale& myScale, int nrColors)
{
    if (nrColors < 1)
        return false;

    myScale.initialize(4, nrColors);

    myScale.keyColor[0] = Crit3DColor(0, 0, 255);         /*!< blue */
    myScale.keyColor[1] = Crit3DColor(64, 196, 64);       /*!< green */
    myScale.keyColor[2] = Crit3DColor(255, 255, 0);       /*!< yellow */
    myScale.keyColor[3] = Crit3DColor(255, 0, 0);         /*!< red */

    return(myScale.classify());
}


bool setDTMScale(Crit3DColorScale& myScale)
{
    myScale.initialize(4, 256);

    myScale.keyColor[0] = Crit3DColor(32, 160, 32);        /*!<  green */
    myScale.keyColor[1] = Crit3DColor(224, 224, 0);        /*!<  yellow */
    myScale.keyColor[2] = Crit3DColor(160, 64, 0);         /*!<  red */
    myScale.keyColor[3] = Crit3DColor(224, 224, 224);      /*!<  light gray */

    return(myScale.classify());
}


bool setLAIScale(Crit3DColorScale& myScale)
{
    myScale.initialize(4, 256);

    myScale.keyColor[0] = Crit3DColor(200, 160, 0);        /*!<  ocra */
    myScale.keyColor[1] = Crit3DColor(160, 160, 0);        /*!<  yellow */
    myScale.keyColor[2] = Crit3DColor(32, 160, 32);        /*!<  dark green */
    myScale.keyColor[3] = Crit3DColor(0, 255, 0);          /*!<  green */

    return(myScale.classify());
}


bool setTemperatureScale(Crit3DColorScale& myScale)
{
    myScale.initialize(5, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 255);         /*!< blue */
    myScale.keyColor[1] = Crit3DColor(64, 196, 64);       /*!< green */
    myScale.keyColor[2] = Crit3DColor(255, 255, 0);       /*!< yellow */
    myScale.keyColor[3] = Crit3DColor(255, 0, 0);         /*!< red */
    myScale.keyColor[4] = Crit3DColor(128, 0, 128);       /*!< violet */

    return(myScale.classify());
}


bool setSlopeStabilityScale(Crit3DColorScale& myScale)
{
    myScale.initialize(5, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 0);           /*!< black */
    myScale.keyColor[1] = Crit3DColor(128, 0, 128);       /*!< violet */
    myScale.keyColor[2] = Crit3DColor(255, 0, 0);         /*!< red */
    myScale.keyColor[3] = Crit3DColor(255, 255, 0);       /*!< yellow */
    myScale.keyColor[4] = Crit3DColor(64, 196, 64);       /*!< green */

    return(myScale.classify());
}


bool setAnomalyScale(Crit3DColorScale& myScale)
{
    myScale.initialize(5, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 255);         /*!< blue */
    myScale.keyColor[1] = Crit3DColor(64, 196, 64);       /*!< green */
    myScale.keyColor[2] = Crit3DColor(255, 255, 255);     /*!< white */
    myScale.keyColor[3] = Crit3DColor(255, 0, 0);         /*!< red */
    myScale.keyColor[4] = Crit3DColor(128, 0, 128);       /*!< violet */

    return(myScale.classify());
}


bool setPrecipitationScale(Crit3DColorScale& myScale)
{
    myScale.initialize(6, 256);

    myScale.keyColor[0] = Crit3DColor(255, 255, 255);      /*!< white */
    myScale.keyColor[1] = Crit3DColor(0, 0, 255);          /*!< blue */
    myScale.keyColor[2] = Crit3DColor(64, 196, 64);        /*!< green */
    myScale.keyColor[3] = Crit3DColor(255, 255, 0);        /*!< yellow */
    myScale.keyColor[4] = Crit3DColor(255, 0, 0);          /*!< red */
    myScale.keyColor[5] = Crit3DColor(128, 0, 128);        /*!< violet */

    return(myScale.classify());
}


bool setCenteredScale(Crit3DColorScale& myScale)
{
    myScale.initialize(5, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 255);         /*!< blue */
    myScale.keyColor[1] = Crit3DColor(64, 196, 64);       /*!< green */
    myScale.keyColor[2] = Crit3DColor(255, 255, 255);     /*!< white */
    myScale.keyColor[3] = Crit3DColor(255, 255, 0);       /*!< yellow */
    myScale.keyColor[4] = Crit3DColor(255, 0, 0);         /*!< red */

    return(myScale.classify());
}


bool setCircolarScale(Crit3DColorScale& myScale)
{
    myScale.initialize(5, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 255);         /*!< blue */
    myScale.keyColor[1] = Crit3DColor(255, 255, 0);       /*!< yellow */
    myScale.keyColor[2] = Crit3DColor(255, 0, 0);         /*!< red */
    myScale.keyColor[3] = Crit3DColor(0, 255, 0);         /*!< green */
    myScale.keyColor[4] = Crit3DColor(0, 0, 255);         /*!< blue */

    return(myScale.classify());
}

bool setRelativeHumidityScale(Crit3DColorScale& myScale)
{
    myScale.initialize(3, 256);

    myScale.keyColor[0] = Crit3DColor(128, 0, 0);          /*!< dark red */
    myScale.keyColor[1] = Crit3DColor(255, 255, 0);        /*!< yellow */
    myScale.keyColor[2] = Crit3DColor(0, 0, 255);          /*!< blue */

    return(myScale.classify());
}


bool setWindIntensityScale(Crit3DColorScale& myScale)
{
    myScale.initialize(3, 256);

    myScale.keyColor[0] = Crit3DColor(32, 128, 32);        /*!< dark green */
    myScale.keyColor[1] = Crit3DColor(255, 255, 0);        /*!< yellow */
    myScale.keyColor[2] = Crit3DColor(255, 0, 0);          /*!< red */

    return(myScale.classify());
}

bool setRadiationScale(Crit3DColorScale& myScale)
{
    myScale.initialize(4, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 255);          /*!< blue */
    myScale.keyColor[1] = Crit3DColor(255, 255, 0);        /*!< yellow */
    myScale.keyColor[2] = Crit3DColor(255, 0, 0);          /*!< red */
    myScale.keyColor[3] = Crit3DColor(128, 0, 128);        /*!< violet */

    return myScale.classify();
}

bool setSurfaceWaterScale(Crit3DColorScale& myScale)
{
    myScale.initialize(5, 256);

    myScale.keyColor[0] = Crit3DColor(255, 255, 255);      /*!< white */
    myScale.keyColor[1] = Crit3DColor(0, 255, 255);        /*!< cyan */
    myScale.keyColor[2] = Crit3DColor(0, 0, 255);          /*!< blue */
    myScale.keyColor[3] = Crit3DColor(128, 0, 255);        /*!< violet */
    myScale.keyColor[4] = Crit3DColor(255, 0, 0);          /*!< red */

    return(myScale.classify());
}

bool setGrayScale(Crit3DColorScale& myScale)
{
    myScale.initialize(2, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 0);
    myScale.keyColor[1] = Crit3DColor(255, 255, 255);

    return myScale.classify();
}

bool setBlackScale(Crit3DColorScale& myScale)
{
    myScale.initialize(2, 256);

    myScale.keyColor[0] = Crit3DColor(0, 0, 0);
    myScale.keyColor[1] = Crit3DColor(0, 0, 0);

    return myScale.classify();
}

void mixColors(const Crit3DColor &backColor, const Crit3DColor &foreColor, Crit3DColor &outColor, float alpha)
{
    alpha = std::clamp(alpha, 0.f, 1.f);

    auto mix = [alpha](short back, short fore) -> short
    {
        return short(std::lround(back * (1.f - alpha) + fore * alpha));
    };

    outColor.red = mix(backColor.red, foreColor.red);
    outColor.green = mix(backColor.green, foreColor.green);
    outColor.blue = mix(backColor.blue, foreColor.blue);
}


/*!
 * \brief roundColorScale
 * the step is rounded to its order of magnitude (one digit more if lessRounded),
 * the minimum is aligned to the same unit
 * It requires that nrColors is a multiply of nrIntervals for a correct visualization in the colors legend.
 * It is projected for a legend of nrIntervals+1 levels (i.e 4 intervals = 5 levels)
 * \param lessRounded if true the round is on more digit
 */
bool roundColorScale(Crit3DColorScale& myScale, int nrIntervals, bool lessRounded)
{
    if (isEqual(myScale.minimum(), NODATA) || isEqual(myScale.maximum(), NODATA)
        || myScale.maximum() < myScale.minimum() || nrIntervals < 1)
        return false;

    double minValue = myScale.minimum();
    double maxValue = myScale.maximum();

    if (isEqual(minValue, maxValue))
    {
        myScale.setMaximum(maxValue + 0.1);
        if (! isEqual(minValue, 0))
            myScale.setMinimum(minValue - 0.1);
        return true;
    }

    // rounding unit: order of magnitude of the step (one digit more if lessRounded)
    const double step = (maxValue - minValue) / nrIntervals;
    double unit = pow(10., floor(log10(step)));
    if (lessRounded)
        unit /= 10.;

    double roundStep = ceil(step / unit - 1e-9) * unit;
    const double roundMin = floor(minValue / unit + 1e-9) * unit;

    // the aligned minimum can shift the range: widen the step until it covers the maximum
    while (roundMin + roundStep * nrIntervals < maxValue - 1e-9 * unit)
        roundStep += unit;

    myScale.setMinimum(roundMin);
    myScale.setMaximum(roundMin + roundStep * nrIntervals);
    return true;
}
