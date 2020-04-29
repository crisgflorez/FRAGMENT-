"""
Read TOB1 data file into structured numpy array.
Adapted from: 
    https://github.com/usda-ars-ussl/fluxpart/blob/master/fluxpart/util.py
    https://github.com/amm042/pypakutil/blob/master/examples/pakbus.py
See also: 
    https://docs.scipy.org/doc/numpy-1.15.0/user/basics.types.html
    https://www.manualslib.com/manual/538331/Campbell-Loggernet.html?page=515#manual
Author: 
    Ramon Crehuet
"""

import struct
import pandas as pd
datatype = {
    #
    # data type summary table, check Appendix A for details
    # BMP5 Transparent Commands Manual, Rev. 9/08, Campbell Scientific Inc., 2008
    # Set some type into uppercase as this is how they are read (R.C.)
    # From https://github.com/amm042/pypakutil/blob/master/examples/pakbus.py
    #
    # name        code        format        size
    #
    'Byte':     { 'code':  1, 'fmt': 'B',   'size': 1 },
    'UInt2':    { 'code':  2, 'fmt': '>H',  'size': 2 },
    'UInt4':    { 'code':  3, 'fmt': '>L',  'size': 4 },
    'Int1':     { 'code':  4, 'fmt': 'b',   'size': 1 },
    'Int2':     { 'code':  5, 'fmt': '>h',  'size': 2 },
    'Int4':     { 'code':  6, 'fmt': '>l',  'size': 4 },
    'FP2':      { 'code':  7, 'fmt': '>H',  'size': 2 },
    'FP3':      { 'code': 15, 'fmt': '3c',  'size': 3 },
    'FP4':      { 'code':  8, 'fmt': '4c',  'size': 4 },
    'IEEE4B':   { 'code':  9, 'fmt': '>f',  'size': 4 },
    'IEEE8B':   { 'code': 18, 'fmt': '>d',  'size': 8 },
    'Bool8':    { 'code': 17, 'fmt': 'B',   'size': 1 },
    'Bool':     { 'code': 10, 'fmt': 'B',   'size': 1 },
    'Bool2':    { 'code': 27, 'fmt': '>H',  'size': 2 },
    'Bool4':    { 'code': 28, 'fmt': '>L',  'size': 4 },
    'Sec':      { 'code': 12, 'fmt': '>l',  'size': 4 },
    'USec':     { 'code': 13, 'fmt': '6c',  'size': 6 },
    'NSec':     { 'code': 14, 'fmt': '>2l', 'size': 8 },
    'ASCII':    { 'code': 11, 'fmt': 's',   'size': None },
    'ASCIIZ':   { 'code': 16, 'fmt': 's',   'size': None },
    'SHORT':    { 'code': 19, 'fmt': '<h',  'size': 2 },
    'LONG':     { 'code': 20, 'fmt': '<l',  'size': 4 },
    'USHORT':   { 'code': 21, 'fmt': '<H',  'size': 2 },
    'ULONG':    { 'code': 22, 'fmt': '<L',  'size': 4 },
    'IEEE4L':   { 'code': 24, 'fmt': '<f',  'size': 4 },
    'IEEE8L':   { 'code': 25, 'fmt': '<d',  'size': 8 },
    'SecNano':  { 'code': 23, 'fmt': '<2l', 'size': 8 },
    'IEEE4':    { 'code': 29, 'fmt': '<f',  'size': 4 },        # MKLOSE - add IEEE4 directive
}

#
# Decode binary data according to data type
#
# From: https://github.com/amm042/pypakutil/blob/master/examples/pakbus.py
#

def decode_bin(Types, buff, length = 1):
    # Types:   List of strings containing data types for fields
    # buff:    Buffer containing binary data
    # length:  length of ASCII string (optional)

    offset = 0 # offset into buffer
    values = [] # list of values to return
    for Type in Types:
        # get default format and size for Type
        fmt = datatype[Type]['fmt']
        size = datatype[Type]['size']

        if Type == 'ASCIIZ': # special handling: nul-terminated string
            nul = buff.find('\0', offset) # find first '\0' after offset
            value = buff[offset:nul] # return string without trailing '\0'
            size = len(value) + 1
        elif Type == 'ASCII': # special handling: fixed-length string
            size = length
            value = buff[offset:offset + size] # return fixed-length string
        elif Type == 'FP2': # special handling: FP2 floating point number
            fp2 = struct.unpack(fmt, buff[offset:offset+size])
            mant = fp2[0] & 0x1FFF    # mantissa is in bits 1-13
            exp  = fp2[0] >> 13 & 0x3 # exponent is in bits 14-15
            sign = fp2[0] >> 15       # sign is in bit 16
            value = ((-1)**sign * float(mant) / 10**exp, )
        else:                # default decoding scheme
            if len(buff[offset:offset+size]) != 0:
                value = struct.unpack(fmt, buff[offset:offset+size])
            else:
                break

        # un-tuple single values
        if len(value) == 1:
            value = value[0]

        values.append(value)
        offset += size

    # Return decoded values
    return values

def read(filename):
    """
    Read a tob1 binary file and returns a pandas dataframe
    """
    all_data = []
    #This is adapted from https://github.com/usda-ars-ussl/fluxpart/blob/master/fluxpart/util.py

    with open(filename, "rb") as f:
        f.readline()
        names = f.readline().decode().strip().replace('"', "").split(",")
        f.readline()
        f.readline()
        types = f.readline().decode().strip().replace('"', "").split(",")
        bytes_record = sum([datatype[t]['size'] for t in types])
        while True:
            data = f.read(bytes_record)
            if not data: 
                break
            else:
                all_data.append(decode_bin(types,data))
    
    return pd.DataFrame.from_records(all_data, columns=names)

