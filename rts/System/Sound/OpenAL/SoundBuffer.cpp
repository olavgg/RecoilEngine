/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "SoundBuffer.h"


#include "System/Sound/SoundLog.h"
#include "ALShared.h"
#include "System/Platform/byteorder.h"
#include "OggDecoder.h"
#include "Mp3Decoder.h"

#include <vorbis/vorbisfile.h>
#include <ogg/ogg.h>
#include <algorithm>
#include <cassert>
#include <cstring>


SoundBuffer::bufferMapT SoundBuffer::bufferMap;
SoundBuffer::bufferVecT SoundBuffer::buffers;


#pragma pack(push, 1)
// Header copied from WavLib by Michael McTernan
struct WAVHeader
{
	std::uint8_t riff[4];        // "RIFF"
	std::int32_t totalLength;
	std::uint8_t wavefmt[8];     // WAVEfmt "
	std::int32_t length;         // Remaining length 4 bytes
	std::int16_t format_tag;
	std::int16_t channels;       // Mono=1 Stereo=2
	std::int32_t SamplesPerSec;
	std::int32_t AvgBytesPerSec;
	std::int16_t BlockAlign;
	std::int16_t BitsPerSample;
	std::uint8_t data[4];        // "data"
	std::int32_t datalen;        // Raw data length 4 bytes
};
#pragma pack(pop)


SoundBuffer::DecodedData SoundBuffer::DecodeWAV(const std::string& file, const std::vector<std::uint8_t>& buffer)
{
	DecodedData out;
	if (buffer.size() < sizeof(WAVHeader)) {
		LOG_L(L_ERROR, "[%s(%s)] invalid header", __func__, file.c_str());
		return out;
	}

	WAVHeader header;
	std::memcpy(&header, buffer.data(), sizeof(WAVHeader));

	if (memcmp(header.riff, "RIFF", 4) || memcmp(header.wavefmt, "WAVEfmt", 7)) {
		LOG_L(L_ERROR, "[%s(%s)] invalid header", __func__, file.c_str());
		return out;
	}

#define hswabword(c) swabWordInPlace(header.c)
#define hswabdword(c) swabDWordInPlace(header.c)
	hswabword(format_tag);
	hswabword(channels);
	hswabword(BlockAlign);
	hswabword(BitsPerSample);

	hswabdword(totalLength);
	hswabdword(length);
	hswabdword(SamplesPerSec);
	hswabdword(AvgBytesPerSec);
	hswabdword(datalen);
#undef hswabword
#undef hswabdword

	if (header.format_tag != 1) { // Microsoft PCM format?
		LOG_L(L_ERROR, "[%s(%s)] invalid format tag", __func__, file.c_str());
		return out;
	}

	ALenum format;
	if (header.channels == 1) {
		if (header.BitsPerSample == 8) format = AL_FORMAT_MONO8;
		else if (header.BitsPerSample == 16) format = AL_FORMAT_MONO16;
		else {
			LOG_L(L_ERROR, "[%s(%s)] invalid number of bits per sample (mono; %d)", __func__, file.c_str(), header.BitsPerSample);
			return out;
		}
	}
	else if (header.channels == 2) {
		if (header.BitsPerSample == 8) format = AL_FORMAT_STEREO8;
		else if (header.BitsPerSample == 16) format = AL_FORMAT_STEREO16;
		else {
			LOG_L(L_ERROR, "[%s(%s)] invalid number of bits per sample (stereo; %d)", __func__, file.c_str(), header.BitsPerSample);
			return out;
		}
	}
	else {
		LOG_L(L_ERROR, "[%s(%s)] invalid number of channels (%d)", __func__, file.c_str(), header.channels);
		return out;
	}

	if (static_cast<unsigned>(header.datalen) > buffer.size() - sizeof(WAVHeader)) {
		LOG_L(L_ERROR,
				"[%s(%s)] data length %i greater than actual data length %i",
				__func__, file.c_str(), header.datalen,
				(int)(buffer.size() - sizeof(WAVHeader)));

		header.datalen = std::uint32_t(buffer.size() - sizeof(WAVHeader))&(~std::uint32_t((header.BitsPerSample*header.channels)/8 -1));
	}

	out.filename = file;
	out.format = format;
	out.channels = header.channels;
	out.rate = header.SamplesPerSec;
	out.length = float(header.datalen) / (header.channels * header.SamplesPerSec * header.BitsPerSample);
	if (header.datalen > 0) {
		out.pcm.assign(buffer.data() + sizeof(WAVHeader), buffer.data() + sizeof(WAVHeader) + header.datalen);
	}
	out.ok = true;
	return out;
}

SoundBuffer::DecodedData SoundBuffer::DecodeVorbis(const std::string& file, const std::vector<std::uint8_t>& buffer)
{
	DecodedData out;
	OggDecoder decoder;
	if (!decoder.LoadData(buffer.data(), buffer.size()))
		return out;

	ALenum format;
	switch (decoder.GetChannels()) {
		case  1: { format = AL_FORMAT_MONO16  ; } break;
		case  2: { format = AL_FORMAT_STEREO16; } break;
		default: {
			LOG_L(L_ERROR, "[%s(%s)] invalid number of channels (%i)", __func__, file.c_str(), decoder.GetChannels());
			return out;
		}
	}

	size_t pos = 0;
	int section = 0;
	long read = 0;

	out.pcm.resize(DECODE_BUFFER_SIZE);

	do {
		// enlarge buffer so ov_read has enough space
		if ((4 * pos) > (3 * out.pcm.size()))
			out.pcm.resize(out.pcm.size() * 2);
		switch ((read = decoder.Read(&out.pcm[pos], out.pcm.size() - pos, 0, 2, 1, &section))) {
			case OV_HOLE:
				LOG_L(L_WARNING, "[%s(%s)] garbage or corrupt page in stream (non-fatal)", __func__, file.c_str());
				continue; // read next
			case OV_EBADLINK:
				LOG_L(L_WARNING, "[%s(%s)] corrupted stream", __func__, file.c_str());
				return DecodedData{}; // abort
			case OV_EINVAL:
				LOG_L(L_WARNING, "[%s(%s)] corrupted headers", __func__, file.c_str());
				return DecodedData{}; // abort
			default:
				break; // all good
		}

		pos += read;
	} while (read > 0); // read == 0 indicated EOF, read < 0 is error

	out.pcm.resize(pos);
	out.filename = file;
	out.format = format;
	out.channels = decoder.GetChannels();
	out.rate = decoder.GetRate();
	out.length = decoder.GetTotalTime();
	out.ok = true;
	return out;
}

SoundBuffer::DecodedData SoundBuffer::DecodeMp3(const std::string& file, const std::vector<std::uint8_t>& buffer)
{
	DecodedData out;
	auto decoder = Mp3Decoder();
	if (!decoder.LoadData(buffer.data(), buffer.size()))
		return out;

	ALenum format;
	switch (decoder.GetChannels()) {
		case  1: { format = AL_FORMAT_MONO16  ; } break;
		case  2: { format = AL_FORMAT_STEREO16; } break;
		default: {
			LOG_L(L_ERROR, "[%s(%s)] invalid number of channels (%i)", __func__, file.c_str(), decoder.GetChannels());
			return out;
		}
	}

	size_t pos = 0;
	long read = 0;

	out.pcm.resize(DECODE_BUFFER_SIZE);

	do {
		if ((4 * pos) > (3 * out.pcm.size()))
			out.pcm.resize(out.pcm.size() * 2);
		read = decoder.Read(&out.pcm[pos], out.pcm.size() - pos, 0, 0, 0, 0);
		if (read < 0) {
			LOG_L(L_WARNING, "[%s(%s)] corrupt page in stream: %ld", __func__, file.c_str(), read);
			return DecodedData{}; // abort
		}

		pos += read;
	} while (read > 0); // read == 0 indicated EOF, read < 0 is error

	out.pcm.resize(pos);
	out.filename = file;
	out.format = format;
	out.channels = decoder.GetChannels();
	out.rate = decoder.GetRate();
	out.length = decoder.GetTotalTime();
	out.ok = true;
	return out;
}

bool SoundBuffer::UploadDecoded(const DecodedData& decoded)
{
	if (!decoded.ok)
		return false;

	if (decoded.pcm.empty() || !AlGenBuffer(decoded.filename, decoded.format, decoded.pcm.data(), decoded.pcm.size(), decoded.rate))
		LOG_L(L_WARNING, "[%s(%s)] failed generating buffer", __func__, decoded.filename.c_str());

	filename = decoded.filename;
	channels = decoded.channels;
	length   = decoded.length;
	return true;
}

bool SoundBuffer::LoadWAV(const std::string& file, const std::vector<std::uint8_t>& buffer)
{
	return UploadDecoded(DecodeWAV(file, buffer));
}

bool SoundBuffer::LoadVorbis(const std::string& file, const std::vector<std::uint8_t>& buffer)
{
	return UploadDecoded(DecodeVorbis(file, buffer));
}

bool SoundBuffer::LoadMp3(const std::string& file, const std::vector<std::uint8_t>& buffer)
{
	return UploadDecoded(DecodeMp3(file, buffer));
}

bool SoundBuffer::AlGenBuffer(const std::string& file, ALenum format, const std::uint8_t* data, size_t datalength, int rate)
{
	alGenBuffers(1, &id);
	if (!CheckError("SoundBuffer::alGenBuffers"))
		return false;
	alBufferData(id, format, (ALvoid*) data, datalength, rate);
	return CheckError("SoundBuffer::alBufferData");
}

bool SoundBuffer::Release() {
	if (id == 0)
		return false;
	alDeleteBuffers(1, &id);
	return true;
}


int SoundBuffer::BufferSize() const
{
	ALint size;
	alGetBufferi(id, AL_SIZE, &size);
	return static_cast<int>(size);
}


size_t SoundBuffer::GetId(const std::string& name)
{
	const auto it = bufferMap.find(name);

	if (it != bufferMap.end())
		return it->second;

	return 0;
}

SoundBuffer& SoundBuffer::GetById(const size_t id)
{
	assert(id < buffers.size());
	return buffers.at(id);
}


size_t SoundBuffer::AllocedSize()
{
	size_t numBytes = 0;
	for (auto it = ++buffers.cbegin(); it != buffers.cend(); ++it)
		numBytes += it->BufferSize();
	return numBytes;
}

size_t SoundBuffer::Insert(SoundBuffer&& buffer)
{
	const size_t bufId = buffers.size();

	bufferMap[buffer.GetFilename()] = bufId;
	buffers.emplace_back(std::move(buffer));

	return bufId;
}

