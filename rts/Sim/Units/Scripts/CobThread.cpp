/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */


#include "CobThread.h"

#include "CobDeferredCallin.h"
#include "CobFile.h"
#include "CobInstance.h"
#include "CobOpCodes.h"
#include "CobEngine.h"
#include "Sim/Misc/GlobalConstants.h"
#include "Sim/Misc/GlobalSynced.h"
#include "Sim/MoveTypes/MoveType.h"

#include "System/Misc/TracyDefs.h"

namespace {
// Subset of CobDefines.h GET constants inlined in the VM loop (CobDefines.h cannot be
// included alongside CobOpCodes.h because both define PLAY_SOUND).
constexpr int COB_GET_HEALTH             =   4;
constexpr int COB_GET_BUILD_PERCENT_LEFT =  17;
constexpr int COB_GET_IN_WATER           =  28;
constexpr int COB_GET_CURRENT_SPEED      =  29;
constexpr int COB_GET_MY_ID              =  71;
constexpr int COB_GET_MAX_SPEED          =  75;
constexpr int COB_GET_HEADING            =  82;
constexpr int COB_GET_MIN                = 131;
constexpr int COB_GET_MAX                = 132;
constexpr int COB_GET_ABS                = 133;
constexpr int COB_GET_GAME_FRAME         = 134;
}

CR_BIND(CCobThread, )

CR_REG_METADATA(CCobThread, (
	CR_MEMBER(cobInst),
	CR_IGNORED(cobFile),

	CR_MEMBER(id),
	CR_MEMBER(pc),

	CR_MEMBER(wakeTime),
	CR_MEMBER(paramCount),
	CR_MEMBER(retCode),
	CR_MEMBER(cbParam),
	CR_MEMBER(signalMask),

	CR_MEMBER(waitAxis),
	CR_MEMBER(waitPiece),

	CR_IGNORED(errorCounter),

	CR_MEMBER(cbType),
	CR_MEMBER(state),
	CR_IGNORED(registeredInOwner),
	CR_IGNORED(poolSlot),

	CR_MEMBER(luaArgs),
	CR_MEMBER(callStack),
	CR_MEMBER(dataStack)
))

CR_BIND(CCobThread::CallInfo,)

CR_REG_METADATA_SUB(CCobThread, CallInfo,(
	CR_MEMBER(functionId),
	CR_MEMBER(returnAddr),
	CR_MEMBER(stackTop)
))

std::vector<decltype(CCobThread::dataStack)> CCobThread::freeDataStacks;
std::vector<decltype(CCobThread::callStack)> CCobThread::freeCallStacks;

CCobThread::CCobThread(CCobInstance* _cobInst)
	: cobInst(_cobInst)
	, cobFile(_cobInst->cobFile)
{
	// If there are any free data and call stacks available, reuse them by 
	// moving them to the current thread's data and call stack variables to
	// amortize memory allocations.
	if (!freeDataStacks.empty()) {
		assert(freeDataStacks.size() == freeCallStacks.size());
		dataStack = std::move(freeDataStacks.back());
		freeDataStacks.pop_back();
		callStack = std::move(freeCallStacks.back());
		freeCallStacks.pop_back();
	} else {
    	// These reservation sizes were experimentally obtained from a few
    	// games in BAR, but regardless of the game being played, the size of
    	// all stacks in use will over time converge to the max size because we
    	// are reusing vectors from older threads.
		dataStack.reserve(16);
		callStack.reserve(4);
	}
	memset(&luaArgs[0], 0, MAX_LUA_COB_ARGS * sizeof(luaArgs[0]));
}

CCobThread::~CCobThread()
{
	RECOIL_DETAILED_TRACY_ZONE;
	Stop();

	if (dataStack.capacity() > 0) {
		dataStack.clear();
		freeDataStacks.emplace_back(std::move(dataStack));
		callStack.clear();
		freeCallStacks.emplace_back(std::move(callStack));
	}
}

CCobThread& CCobThread::operator = (CCobThread&& t) {
	id = t.id;
	pc = t.pc;

	wakeTime = t.wakeTime;
	paramCount = t.paramCount;
	retCode = t.retCode;
	cbParam = t.cbParam;
	signalMask = t.signalMask;

	waitAxis = t.waitAxis;
	waitPiece = t.waitPiece;

	std::memcpy(luaArgs, t.luaArgs, sizeof(luaArgs));

	callStack = std::move(t.callStack);
	dataStack = std::move(t.dataStack);
	// execTrace = std::move(t.execTrace);

	state = t.state;
	cbType = t.cbType;
	registeredInOwner = t.registeredInOwner; t.registeredInOwner = false;

	cobInst = t.cobInst; t.cobInst = nullptr;
	cobFile = t.cobFile; t.cobFile = nullptr;
	return *this;
}

CCobThread& CCobThread::operator = (const CCobThread& t) {
	id = t.id;
	pc = t.pc;

	wakeTime = t.wakeTime;
	paramCount = t.paramCount;
	retCode = t.retCode;
	cbParam = t.cbParam;
	signalMask = t.signalMask;

	waitAxis = t.waitAxis;
	waitPiece = t.waitPiece;

	std::memcpy(luaArgs, t.luaArgs, sizeof(luaArgs));

	callStack = t.callStack;
	dataStack = t.dataStack;
	// execTrace = t.execTrace;

	state = t.state;
	cbType = t.cbType;
	registeredInOwner = t.registeredInOwner;

	cobInst = t.cobInst;
	cobFile = t.cobFile;
	return *this;
}


void CCobThread::Start(int functionId, int sigMask, const std::array<int, 1 + MAX_COB_ARGS>& args, bool schedule)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(callStack.size() == 0);

	state = Run;
	pc = cobFile->scriptOffsets[functionId];

	paramCount = args[0];
	signalMask = sigMask;

	CallInfo& ci = PushCallStackRef();
	ci.functionId = functionId;
	ci.returnAddr = -1;
	ci.stackTop   = 0;

	// copy arguments; args[0] holds the count
	// handled by InitStack if thread has a parent that STARTs it,
	// in which case args[0] is 0 and stack already contains data
	if (paramCount > 0) {
		dataStack.assign(args.begin() + 1, args.begin() + 1 + paramCount);
	}

	// add to scheduler
	if (schedule)
		cobEngine->ScheduleThread(this);
}

void CCobThread::Stop()
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (cobInst == nullptr)
		return;

	if (cbType != CCobInstance::CBNone)
		cobInst->ThreadCallback(cbType, retCode, cbParam);

	if (registeredInOwner) {
		cobInst->RemoveThreadID(id);
		registeredInOwner = false;
	}
	SetState(Dead);

	cobInst = nullptr;
	cobFile = nullptr;
}

void CCobThread::PrefetchStacks() const
{
	__builtin_prefetch(callStack.data());
	__builtin_prefetch(dataStack.data());
	__builtin_prefetch(cobInst);
	__builtin_prefetch(reinterpret_cast<const char*>(cobInst) + 64);
	__builtin_prefetch(reinterpret_cast<const char*>(cobInst) + 128);
}

void CCobThread::PrefetchOwner() const
{
	__builtin_prefetch(cobFile->code.data() + pc);
	__builtin_prefetch(cobFile->compactCode.data() + pc);
	__builtin_prefetch(cobInst->staticVars.data());
	cobInst->PrefetchAnims();
}

void CCobThread::ResetForReuse()
{
	Stop();
	callStack.clear();
	dataStack.clear();
	id = -1;
	pc = 0;
	wakeTime = 0;
	paramCount = 0;
	retCode = 0;
	cbParam = 0;
	signalMask = 0;
	waitAxis = -1;
	waitPiece = -1;
	cbType = CCobInstance::CBNone;
	state = Dead;
	registeredInOwner = false;
	poolSlot = UINT32_MAX;
}

void CCobThread::ReinitInPlace(CCobInstance* _cobInst, int threadID)
{
	cobInst = _cobInst;
	cobFile = _cobInst->cobFile;
	id = threadID;
	pc = 0;
	wakeTime = 0;
	paramCount = 0;
	retCode = -1;
	cbParam = 0;
	signalMask = 0;
	waitAxis = -1;
	waitPiece = -1;
	errorCounter = 100;
	cbType = CCobInstance::CBNone;
	state = Init;
	registeredInOwner = false;
	callStack.clear();
	dataStack.clear();
	if (dataStack.capacity() < 32) {
		dataStack.reserve(32);
	}
	if (callStack.capacity() < 8) {
		callStack.reserve(8);
	}
	memset(&luaArgs[0], 0, MAX_LUA_COB_ARGS * sizeof(luaArgs[0]));
}


const std::string& CCobThread::GetName()
{
	RECOIL_DETAILED_TRACY_ZONE;
	return cobFile->scriptNames[callStack[0].functionId];
}


int CCobThread::CheckStack(unsigned int size, bool warn)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (size <= dataStack.size())
		return size;

	if (warn) {
		char msg[512];
		const char* fmt =
			"stack-size mismatch: need %u but have %d arguments "
			"(too many passed to function or too few returned?)";

		SNPRINTF(msg, sizeof(msg), fmt, size, dataStack.size());
		ShowError(msg);
	}

	return dataStack.size();
}

void CCobThread::InitStack(unsigned int n, CCobThread* t)
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(dataStack.size() == 0);

	// move n arguments from caller's stack onto our own
	for (unsigned int i = 0; i < n; ++i) {
		PushDataStack(t->PopDataStack());
	}
}

#if 0
#define GET_LONG_PC() (cobFile->code[pc++])
#else
// mantis #5981
#define GET_LONG_PC() (cobFile->code.at(pc++))
#endif

bool CCobThread::Tick()
{
	assert(state != Sleep);
	assert(cobInst != nullptr);

	if (IsDead())
		return false;

	ZoneScoped;

	state = Run;

	CCobFile* const file = cobFile;
	CCobInstance* const inst = cobInst;
	CUnit* const unit = inst->GetUnit();
	int* const codePtr = file->code.data();
	uint8_t* const opPtr = file->compactCode.data();
	const size_t codeSize = file->code.size();
	std::vector<int>& ds = dataStack;

	int curPc = pc;
	int curStackFrame = !callStack.empty() ? callStack.back().stackTop : 0;
	int r1, r2, r3, r4, r5, r6;

	auto fetchWord = [&]() -> int {
		if unlikely(static_cast<size_t>(curPc) >= codeSize)
			return file->code.at(curPc++);
		return codePtr[curPc++];
	};
	auto fetchOp = [&]() -> uint8_t {
		if unlikely(static_cast<size_t>(curPc) >= codeSize) {
			(void)file->code.at(curPc++);
			return COB_OP_UNKNOWN;
		}
		return opPtr[curPc++];
	};
	auto popVal = [&]() -> int {
		if unlikely(ds.empty())
			return 0;
		const int ret = ds.back();
		ds.pop_back();
		return ret;
	};
	auto pushVal = [&](int v) {
		ds.push_back(v);
	};

	// Dense 0..64 switch compiles to a single indirect jump table without the
	// N^2 CFG edge explosion and register spilling caused by 65 computed-goto sites.
	#define COB_DISPATCH_START() while (state == Run) { switch (fetchOp()) {
	#define COB_OP(name) case COB_OP_##name:
	#define COB_NEXT_FAST() break
	#define COB_NEXT() break

	COB_DISPATCH_START()

		COB_OP(PUSH_CONSTANT) {
			pushVal(fetchWord());
			COB_NEXT_FAST();
		}
		COB_OP(SLEEP) {
			r1 = popVal();
			wakeTime = cobEngine->GetCurrTime() + r1;
			state = Sleep;
			pc = curPc;

			cobEngine->ScheduleThread(this);
			return true;
		}
		COB_OP(SPIN) {
			r1 = fetchWord();
			r2 = fetchWord();
			r3 = popVal(); // speed
			r4 = popVal(); // accel
			pc = curPc;
			inst->Spin(r1, r2, r3, r4);
			COB_NEXT_FAST();
		}
		COB_OP(STOP_SPIN) {
			r1 = fetchWord();
			r2 = fetchWord();
			r3 = popVal(); // decel
			pc = curPc;
			inst->StopSpin(r1, r2, r3);
			COB_NEXT_FAST();
		}
		COB_OP(RETURN) {
			retCode = popVal();

			const int retAddr = callStack.back().returnAddr;
			if (retAddr == -1) {
				state = Dead;
				pc = curPc;

				// leave values intact on stack in case caller wants to check them
				// callStackSize -= 1;
				return false;
			}

			// return to caller
			curPc = retAddr;
			if (ds.size() > static_cast<size_t>(curStackFrame))
				ds.resize(curStackFrame);

			callStack.pop_back();
			curStackFrame = callStack.back().stackTop;
			COB_NEXT_FAST();
		}

		COB_OP(SHADE) {
			r1 = fetchWord();
			COB_NEXT_FAST();
		}
		COB_OP(DONT_SHADE) {
			r1 = fetchWord();
			COB_NEXT_FAST();
		}
		COB_OP(CACHE) {
			r1 = fetchWord();
			COB_NEXT_FAST();
		}
		COB_OP(DONT_CACHE) {
			r1 = fetchWord();
			COB_NEXT_FAST();
		}

		COB_OP(SIGNATURE_LUA) {
			LOG_L(L_ERROR, "BAD ACCESS: Entered a lua method reference.");
			state = Dead;
			pc = curPc;
			return false;
		}

		COB_OP(BATCH_LUA) {
			pc = curPc;
			DeferredCall(false);
			curPc = pc;
			COB_NEXT();
		}

		COB_OP(CALL) {
			r1 = fetchWord();
			curPc--;

			if (file->scriptNames[r1].find("lua_") == 0) {
				codePtr[curPc - 1] = LUA_CALL;
				opPtr[curPc - 1] = COB_OP_LUA_CALL;
				pc = curPc;
				LuaCall();
				curPc = pc;
				COB_NEXT();
			}

			codePtr[curPc - 1] = REAL_CALL;
			opPtr[curPc - 1] = COB_OP_REAL_CALL;
		} [[fallthrough]];
		COB_OP(REAL_CALL) {
			r1 = fetchWord();
			r2 = fetchWord();

			// do not call zero-length functions
			if (file->scriptLengths[r1] == 0)
				COB_NEXT_FAST();

			CallInfo& ci = PushCallStackRef();
			ci.functionId = r1;
			ci.returnAddr = curPc;
			ci.stackTop = static_cast<int>(ds.size()) - r2;
			curStackFrame = ci.stackTop;

			paramCount = r2;

			// call cobFile->scriptNames[r1]
			curPc = file->scriptOffsets[r1];
			COB_NEXT_FAST();
		}
		COB_OP(LUA_CALL) {
			pc = curPc;
			LuaCall();
			curPc = pc;
			COB_NEXT();
		}

		COB_OP(POP_STATIC) {
			r1 = fetchWord();
			r2 = popVal();

			if (static_cast<size_t>(r1) < inst->staticVars.size())
				inst->staticVars[r1] = r2;
			COB_NEXT_FAST();
		}
		COB_OP(POP_STACK) {
			if likely(!ds.empty())
				ds.pop_back();
			COB_NEXT_FAST();
		}

		COB_OP(START) {
			r1 = fetchWord();
			r2 = fetchWord();

			if (file->scriptLengths[r1] == 0)
				COB_NEXT_FAST();

			pc = curPc;
			cobEngine->EmplaceStartedThread(inst, r1, signalMask, r2, this);
			COB_NEXT_FAST();
		}

		COB_OP(CREATE_LOCAL_VAR) {
			if (paramCount == 0) {
				pushVal(0);
			} else {
				paramCount--;
			}
			COB_NEXT_FAST();
		}
		COB_OP(GET_UNIT_VALUE) {
			r1 = popVal();
			if ((r1 >= LUA0) && (r1 <= LUA9)) {
				pushVal(luaArgs[r1 - LUA0]);
				COB_NEXT_FAST();
			}
			if likely(unit != nullptr) {
				switch (r1) {
					case COB_GET_CURRENT_SPEED:      pushVal(int(unit->speed.w * COBSCALE));                       goto done_get_uv;
					case COB_GET_HEADING:            pushVal(unit->heading);                                       goto done_get_uv;
					case COB_GET_IN_WATER:           pushVal(unit->IsInWater());                                   goto done_get_uv;
					case COB_GET_HEALTH:             pushVal(int((unit->health / unit->maxHealth) * 100.0f));      goto done_get_uv;
					case COB_GET_BUILD_PERCENT_LEFT: pushVal(int((1.0f - unit->buildProgress) * 100));             goto done_get_uv;
					case COB_GET_MAX_SPEED:          pushVal(int(unit->moveType->GetMaxSpeed() * COBSCALE));       goto done_get_uv;
					case COB_GET_GAME_FRAME:         pushVal(gs->frameNum);                                        goto done_get_uv;
					case COB_GET_MY_ID:              pushVal(unit->id);                                            goto done_get_uv;
					default: break;
				}
			}
			pc = curPc;
			r1 = inst->GetUnitVal(r1, 0, 0, 0, 0);
			pushVal(r1);
		done_get_uv:
			COB_NEXT();
		}

		COB_OP(JUMP_NOT_EQUAL) {
			r1 = fetchWord();
			r2 = popVal();

			if (r2 == 0)
				curPc = r1;
			COB_NEXT_FAST();
		}
		COB_OP(JUMP) {
			curPc = fetchWord();
			COB_NEXT_FAST();
		}

		COB_OP(POP_LOCAL_VAR) {
			r1 = fetchWord();
			r2 = popVal();
			ds[curStackFrame + r1] = r2;
			COB_NEXT_FAST();
		}
		COB_OP(PUSH_LOCAL_VAR) {
			r1 = fetchWord();
			pushVal(ds[curStackFrame + r1]);
			COB_NEXT_FAST();
		}

		COB_OP(BITWISE_AND) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = top[-1] & top[-2];
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(r1 & r2);
			}
			COB_NEXT_FAST();
		}
		COB_OP(BITWISE_OR) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = top[-1] | top[-2];
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(r1 | r2);
			}
			COB_NEXT_FAST();
		}
		COB_OP(BITWISE_XOR) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = top[-1] ^ top[-2];
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(r1 ^ r2);
			}
			COB_NEXT_FAST();
		}
		COB_OP(BITWISE_NOT) {
			if likely(!ds.empty()) {
				ds.back() = ~ds.back();
			} else {
				pushVal(~0);
			}
			COB_NEXT_FAST();
		}

		COB_OP(EXPLODE) {
			r1 = fetchWord();
			r2 = popVal();
			pc = curPc;
			inst->Explode(r1, r2);
			COB_NEXT();
		}

		COB_OP(PLAY_SOUND) {
			r1 = fetchWord();
			r2 = popVal();
			pc = curPc;
			inst->PlayUnitSound(r1, r2);
			COB_NEXT_FAST();
		}

		COB_OP(PUSH_STATIC) {
			r1 = fetchWord();

			if (static_cast<size_t>(r1) < inst->staticVars.size())
				pushVal(inst->staticVars[r1]);
			COB_NEXT_FAST();
		}

		COB_OP(SET_NOT_EQUAL) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-1] != top[-2]);
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(int(r1 != r2));
			}
			COB_NEXT_FAST();
		}
		COB_OP(SET_EQUAL) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-1] == top[-2]);
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(int(r1 == r2));
			}
			COB_NEXT_FAST();
		}

		COB_OP(SET_LESS) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-2] < top[-1]);
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				pushVal(int(r1 < r2));
			}
			COB_NEXT_FAST();
		}
		COB_OP(SET_LESS_OR_EQUAL) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-2] <= top[-1]);
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				pushVal(int(r1 <= r2));
			}
			COB_NEXT_FAST();
		}

		COB_OP(SET_GREATER) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-2] > top[-1]);
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				pushVal(int(r1 > r2));
			}
			COB_NEXT_FAST();
		}
		COB_OP(SET_GREATER_OR_EQUAL) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-2] >= top[-1]);
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				pushVal(int(r1 >= r2));
			}
			COB_NEXT_FAST();
		}

		COB_OP(RAND) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				const int lo = top[-2];
				const int hi = top[-1];
				top[-2] = gsRNG.NextInt(hi - lo + 1) + lo;
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				r3 = gsRNG.NextInt(r2 - r1 + 1) + r1;
				pushVal(r3);
			}
			COB_NEXT_FAST();
		}
		COB_OP(EMIT_SFX) {
			r1 = popVal();
			r2 = fetchWord();
			pc = curPc;
			inst->EmitSfx(r1, r2);
			COB_NEXT();
		}
		COB_OP(MUL) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = top[-1] * top[-2];
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(r1 * r2);
			}
			COB_NEXT_FAST();
		}

		COB_OP(SIGNAL) {
			r1 = popVal();
			pc = curPc;
			inst->Signal(r1);
			COB_NEXT();
		}
		COB_OP(SET_SIGNAL_MASK) {
			signalMask = popVal();
			COB_NEXT_FAST();
		}

		COB_OP(TURN) {
			r2 = popVal();
			r1 = popVal();
			r3 = fetchWord(); // piece
			r4 = fetchWord(); // axis

			pc = curPc;
			inst->Turn(r3, r4, r1, r2);
			COB_NEXT_FAST();
		}
		COB_OP(GET) {
			r5 = popVal();
			r4 = popVal();
			r3 = popVal();
			r2 = popVal();
			r1 = popVal();
			if ((r1 >= LUA0) && (r1 <= LUA9)) {
				pushVal(luaArgs[r1 - LUA0]);
				COB_NEXT_FAST();
			}
			if likely(unit != nullptr) {
				switch (r1) {
					case COB_GET_MIN:                pushVal(std::min(r2, r3));                                    goto done_get;
					case COB_GET_MAX:                pushVal(std::max(r2, r3));                                    goto done_get;
					case COB_GET_ABS:                pushVal(std::abs(r2));                                        goto done_get;
					case COB_GET_CURRENT_SPEED:      pushVal(int(unit->speed.w * COBSCALE));                       goto done_get;
					case COB_GET_IN_WATER:           pushVal(unit->IsInWater());                                   goto done_get;
					case COB_GET_BUILD_PERCENT_LEFT: pushVal(int((1.0f - unit->buildProgress) * 100));             goto done_get;
					case COB_GET_MAX_SPEED:          pushVal(int(unit->moveType->GetMaxSpeed() * COBSCALE));       goto done_get;
					case COB_GET_GAME_FRAME:         pushVal(gs->frameNum);                                        goto done_get;
					case COB_GET_HEADING:
						if (r2 <= 0) { pushVal(unit->heading); goto done_get; }
						break;
					case COB_GET_HEALTH:
						if (r2 <= 0) { pushVal(int((unit->health / unit->maxHealth) * 100.0f)); goto done_get; }
						break;
					default: break;
				}
			}
			pc = curPc;
			r6 = inst->GetUnitVal(r1, r2, r3, r4, r5);
			pushVal(r6);
		done_get:
			COB_NEXT();
		}
		COB_OP(ADD) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] += top[-1];
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				pushVal(r1 + r2);
			}
			COB_NEXT_FAST();
		}
		COB_OP(SUB) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] -= top[-1];
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();
				pushVal(r1 - r2);
			}
			COB_NEXT_FAST();
		}

		COB_OP(DIV) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				r2 = top[-1];
				if likely(r2 != 0) {
					top[-2] = top[-2] / r2;
				} else {
					top[-2] = 1000; // infinity!
					pc = curPc;
					ShowError("division by zero");
				}
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();

				if (r2 != 0) {
					r3 = r1 / r2;
				} else {
					r3 = 1000; // infinity!
					pc = curPc;
					ShowError("division by zero");
				}
				pushVal(r3);
			}
			COB_NEXT_FAST();
		}
		COB_OP(MOD) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				r2 = top[-1];
				if likely(r2 != 0) {
					top[-2] = top[-2] % r2;
				} else {
					top[-2] = 0;
					pc = curPc;
					ShowError("modulo division by zero");
				}
				ds.pop_back();
			} else {
				r2 = popVal();
				r1 = popVal();

				if (r2 != 0) {
					pushVal(r1 % r2);
				} else {
					pushVal(0);
					pc = curPc;
					ShowError("modulo division by zero");
				}
			}
			COB_NEXT_FAST();
		}

		COB_OP(MOVE) {
			r1 = fetchWord();
			r2 = fetchWord();
			r4 = popVal();
			r3 = popVal();
			pc = curPc;
			inst->Move(r1, r2, r3, r4);
			COB_NEXT_FAST();
		}
		COB_OP(MOVE_NOW) {
			r1 = fetchWord();
			r2 = fetchWord();
			r3 = popVal();
			pc = curPc;
			inst->MoveNow(r1, r2, r3);
			COB_NEXT_FAST();
		}
		COB_OP(TURN_NOW) {
			r1 = fetchWord();
			r2 = fetchWord();
			r3 = popVal();
			pc = curPc;
			inst->TurnNow(r1, r2, r3);
			COB_NEXT_FAST();
		}
		COB_OP(SCALE) {
			r1 = fetchWord();
			r3 = popVal();
			r2 = popVal();
			pc = curPc;
			inst->Scale(r1, r2, r3);
			COB_NEXT_FAST();
		}
		COB_OP(SCALE_NOW) {
			r1 = fetchWord();
			r2 = popVal();
			pc = curPc;
			inst->ScaleNow(r1, r2);
			COB_NEXT_FAST();
		}

		COB_OP(WAIT_TURN) {
			r1 = fetchWord();
			r2 = fetchWord();

			if (inst->NeedsWait(CCobInstance::ATurn, r1, r2)) {
				state = WaitTurn;
				waitPiece = r1;
				waitAxis = r2;
				pc = curPc;
				return true;
			}
			COB_NEXT_FAST();
		}
		COB_OP(WAIT_MOVE) {
			r1 = fetchWord();
			r2 = fetchWord();

			if (inst->NeedsWait(CCobInstance::AMove, r1, r2)) {
				state = WaitMove;
				waitPiece = r1;
				waitAxis = r2;
				pc = curPc;
				return true;
			}
			COB_NEXT_FAST();
		}
		COB_OP(WAIT_SCALE) {
			r1 = fetchWord();

			if (inst->NeedsWait(CCobInstance::AScale, r1, -1)) {
				state = WaitScale;
				waitPiece = r1;
				waitAxis = -1;
				pc = curPc;
				return true;
			}
			COB_NEXT_FAST();
		}

		COB_OP(SET) {
			r2 = popVal();
			r1 = popVal();

			if ((r1 >= LUA0) && (r1 <= LUA9)) {
				luaArgs[r1 - LUA0] = r2;
				COB_NEXT_FAST();
			}

			pc = curPc;
			inst->SetUnitVal(r1, r2);
			COB_NEXT();
		}

		COB_OP(ATTACH) {
			r3 = popVal();
			r2 = popVal();
			r1 = popVal();
			pc = curPc;
			inst->AttachUnit(r2, r1);
			COB_NEXT();
		}
		COB_OP(DROP) {
			r1 = popVal();
			pc = curPc;
			inst->DropUnit(r1);
			COB_NEXT();
		}

		// like bitwise ops, but only on values 1 and 0
		COB_OP(LOGICAL_NOT) {
			if likely(!ds.empty()) {
				ds.back() = int(ds.back() == 0);
			} else {
				pushVal(1);
			}
			COB_NEXT_FAST();
		}
		COB_OP(LOGICAL_AND) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-1] && top[-2]);
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(int(r1 && r2));
			}
			COB_NEXT_FAST();
		}
		COB_OP(LOGICAL_OR) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int(top[-1] || top[-2]);
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(int(r1 || r2));
			}
			COB_NEXT_FAST();
		}
		COB_OP(LOGICAL_XOR) {
			if likely(ds.size() >= 2) {
				int* top = ds.data() + ds.size();
				top[-2] = int((!!top[-1]) ^ (!!top[-2]));
				ds.pop_back();
			} else {
				r1 = popVal();
				r2 = popVal();
				pushVal(int((!!r1) ^ (!!r2)));
			}
			COB_NEXT_FAST();
		}

		COB_OP(HIDE) {
			r1 = fetchWord();
			pc = curPc;
			inst->SetVisibility(r1, false);
			COB_NEXT_FAST();
		}

		COB_OP(SHOW) {
			r1 = fetchWord();
			pc = curPc;

			const int fnId = LocalFunctionID();
			int i;
			for (i = 0; i < MAX_WEAPONS_PER_UNIT; ++i)
				if (fnId == file->scriptIndex[COBFN_FirePrimary + COBFN_Weapon_Funcs * i])
					break;

			// if true, we are in a Fire-script and should show a special flare effect
			if (i < MAX_WEAPONS_PER_UNIT) {
				inst->ShowFlare(r1);
			} else {
				inst->SetVisibility(r1, true);
			}
			COB_NEXT_FAST();
		}

		COB_OP(UNKNOWN) {
			pc = curPc;
			const int opcode = codePtr[curPc - 1];
			const char* name = file->name.c_str();
			const char* func = file->scriptNames[LocalFunctionID()].c_str();

			LOG_L(L_ERROR, "[COBThread::%s] unknown opcode %x (in %s:%s at %x)", __func__, opcode, name, func, curPc - 1);

			state = Dead;
			return false;
		}

		}
	}
	#undef COB_DISPATCH_START
	#undef COB_OP
	#undef COB_NEXT_FAST
	#undef COB_NEXT

	pc = curPc;
	// can arrive here as dead, through CCobInstance::Signal()
	return (state != Dead);
}

void CCobThread::ShowError(const char* msg)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if ((errorCounter = std::max(errorCounter - 1, 0)) == 0)
		return;

	if (callStack.size() == 0) {
		LOG_L(L_ERROR, "[COBThread::%s] %s outside script execution (?)", __func__, msg);
		return;
	}

	const char* name = cobFile->name.c_str();
	const char* func = cobFile->scriptNames[LocalFunctionID()].c_str();

	LOG_L(L_ERROR, "[COBThread::%s] %s (in %s:%s at %x)", __func__, msg, name, func, pc - 1);
}


void CCobThread::DeferredCall(bool synced)
{
	const int r1 = GET_LONG_PC(); // script id
	const int r2 = GET_LONG_PC(); // arg count

	// Make sure to clean args from stack on exit
	CCobStackGuard guard{&dataStack, r2};

	// sanity checks
	if (!luaRules) {
		retCode = 0;
		return;
	}

	// check script index validity
	if (static_cast<size_t>(r1) >= cobFile->luaScripts.size()) {
		retCode = 0;
		return;
	}

	// setup the parameter array
	auto d = CCobDeferredCallin(cobInst->GetUnit(), cobFile->luaScripts[r1], dataStack, r2);

	cobEngine->AddDeferredCallin(std::move(d));

	// always succeeds
	retCode = 1;
}


void CCobThread::LuaCall()
{
	RECOIL_DETAILED_TRACY_ZONE;
	const int r1 = GET_LONG_PC(); // script id
	const int r2 = GET_LONG_PC(); // arg count

	// Make sure to clean args from stack on exit
	CCobStackGuard guard{&dataStack, r2};

	// setup the parameter array
	const int size = static_cast<int>(dataStack.size());
	const int argCount = std::min(r2, MAX_LUA_COB_ARGS);
	const int start = std::max(0, size - r2);
	const int end = std::min(size, start + argCount);

	for (int a = 0, i = start; i < end; i++) {
		luaArgs[a++] = dataStack[i];
	}

	if (!luaRules) {
		luaArgs[0] = 0; // failure
		return;
	}

	// check script index validity
	if (static_cast<size_t>(r1) >= cobFile->luaScripts.size()) {
		luaArgs[0] = 0; // failure
		return;
	}

	int argsCount = argCount;
	luaRules->syncedLuaHandle.Cob2Lua(cobFile->luaScripts[r1], cobInst->GetUnit(), argsCount, luaArgs);
	retCode = luaArgs[0];
}

void CCobThread::AnimFinished(CUnitScript::AnimType type, int piece, int axis)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (piece != waitPiece || axis != waitAxis)
		return;

	if (!Reschedule(type))
		return;

	state = Run;
	waitPiece = -1;
	waitAxis = -1;

	cobEngine->ScheduleThread(this);
}

