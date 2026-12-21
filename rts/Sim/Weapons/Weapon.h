/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef WEAPON_H
#define WEAPON_H

#include <functional>
#include <vector>

#include "System/Object.h"
#include "Sim/Misc/DamageArray.h"
#include "Sim/Projectiles/ProjectileParams.h"
#include "Sim/Weapons/WeaponTarget.h"
#include "System/float3.h"

class CUnit;
class CWeaponProjectile;
struct WeaponDef;

struct WeaponTargetCand {
	float priority;
	uint32_t orderIdx;
	CUnit* unit;
};

struct WeaponVectorsState {
	float3 relAimFromPos;
	float3 relWeaponMuzzlePos;
	float3 aimFromPos;
	float3 weaponMuzzlePos;
	float3 weaponDir;
};

class CWeapon : public CObject
{
	CR_DECLARE_DERIVED(CWeapon)

public:
	CWeapon(CUnit* owner = nullptr, const WeaponDef* def = nullptr);
	virtual ~CWeapon();
	virtual void Init();

	void SetWeaponNum(int num) { weaponNum = num; }
	void DependentDied(CObject* o) override;
	enum class SlowUpdatePreResult : uint8_t {
		Done = 0,
		NeedsMTAutoTarget = 1,
		NeedsSlavedSync = 2,
	};

	struct SlowCheckResult {
		CWeapon* weapon = nullptr;
		const CUnit* finalTargetUnit = nullptr;
		bool finalTargetIsUser = false;
		bool holdValid = true;
		bool ownerTgtValid = false;
		bool retFireValid = false;
		bool hasAllowAutoTry = false;
		bool allowAutoTryOk = false;
	};

	virtual void SlowUpdate();
	/// Runs the sequential part of SlowUpdate; returns NeedsMTAutoTarget if FindAutoTargetMT can run in parallel,
	/// or NeedsSlavedSync if a slaved weapon did not run its own auto-targeting and should copy slavedTo's target.
	virtual SlowUpdatePreResult SlowUpdatePreAutoTarget();
	/// Runs RNG and weapon vector updates for SlowUpdate; returns true if the weapon participates in MT pre-check.
	virtual bool SlowUpdatePreCheck();
	void PrecomputeSlowUpdateCheckMT(SlowCheckResult& out) const;
	SlowUpdatePreResult CommitSlowUpdateCheck(const SlowCheckResult& res);
	CUnit* FindAutoTargetMT(int threadNum, std::vector<WeaponTargetCand>& targetCands, bool ignoreAvoidTarget = false) const;
	bool CanAutoTargetMT(bool assumeNoTarget = false) const;
	bool IsAutoTargetAllowed() const { return AllowWeaponAutoTarget(); }
	void ApplyAutoTargetResult(CUnit* targetUnit);
	virtual void Update();
	virtual bool SupportsMTUpdate() const { return true; }

	struct MTUpdatePrecompute {
		size_t unitIdx = 0;
		CWeapon* weapon = nullptr;
		SWeaponTarget targetSnap;
		float3 targetPos;
		float3 wantedDir;
		float3 targetUnitPos;
		float3 targetUnitSpeed;
		float3 ownerPosSnap;
		float3 aimFromPosSnap;
		float3 muzzlePosSnap;
		float3 lastRequestedDirSnap;
		int reloadStatusSnap = 0;
		int nextSalvoSnap = 0;
		int lastAimedFrameSnap = 0;
		int ownerLastAttackSnap = 0;
		float rangeSnap = 0.0f;
		bool angleGoodSnap = false;
		bool targetUnitDeadSnap = false;
		bool valid = false;
		bool ownerTargetProbe = false;
		bool wantedDirCacheMiss = false;
		bool newAngleGood = false;
		bool needAimScript = false;
		bool canFire = false;
		bool testedTryTarget = false;
		bool tryTargetOk = false;
	};

	bool CanPrecomputeUpdateMT() const;
	void PrecomputeUpdateMT(MTUpdatePrecompute& out) const;
	bool TryCommitPrecomputedUpdate(const MTUpdatePrecompute& pre, bool unitMutatedPieces = true);

public:
	bool Attack(const SWeaponTarget& newTarget);
	void SetAttackTarget(const SWeaponTarget& newTarget); //< does no validity checks!
	void DropCurrentTarget();
	void AimScriptFinished(bool retCode) { angleGood = retCode; }

	bool HaveTarget() const { return (currentTarget.type != Target_None); }
	bool HaveUnitTarget() const { return (currentTarget.type == Target_Unit); }
	bool HavePosTarget() const { return (currentTarget.type == Target_Pos); }
	bool HaveDeniedInterceptTarget() const;

	const SWeaponTarget& GetCurrentTarget() const { return currentTarget; }
	const float3& GetCurrentTargetPos() const { return currentTargetPos; }

	virtual const float3& GetAimFromPos(bool useMuzzle = false) const { return (useMuzzle? weaponMuzzlePos: aimFromPos); }

	bool HasIncomingProjectile(int projID) const { return (std::find(incomingProjectileIDs.begin(), incomingProjectileIDs.end(), projID) != incomingProjectileIDs.end()); }
	void AddIncomingProjectile(int projID) { incomingProjectileIDs.push_back(projID); }

public:
	/// test if the weapon is able to attack an enemy/mapspot just by its properties (no range check, no FreeLineOfFire check, ...)
	virtual bool TestTarget(const float3& pos, const SWeaponTarget& trg) const;
	/// test if the enemy/mapspot is in range/angle
	virtual bool TestRange(const float3& tgtPos, const SWeaponTarget& trg) const;
	/// test if something is blocking our LineOfFire
	virtual bool HaveFreeLineOfFire(const float3& srcPos, const float3& tgtPos, const SWeaponTarget& trg) const;

	virtual bool CanFire(bool ignoreAngleGood, bool ignoreTargetType, bool ignoreRequestedDir) const;

	bool TryTarget(const SWeaponTarget& trg) const;
	bool TryTargetRotate(const CUnit* unit, bool userTarget, bool manualFire);
	bool TryTargetRotate(float3 tgtPos, bool userTarget, bool manualFire);
	bool TryTargetHeading(short heading, const SWeaponTarget& trg);

	bool WantOwnerRotation() const { return onlyForward; }
public:
	bool CheckTargetAngleConstraint(const float3& worldTargetDir, const float3& worldWeaponDir) const;
	float3 GetTargetBorderPos(const CUnit* targetUnit, const float3& rawTargetPos, const float3& rawTargetDir) const;

	void AdjustTargetPosToWater(float3& tgtPos, bool attackGround) const;
	float3 GetUnitPositionWithError(const CUnit* unit) const;
	float3 GetUnitLeadTargetPos(const CUnit* unit) const;
	float3 GetLeadTargetPos(const SWeaponTarget& target) const;

	float TargetWeight(const CUnit* unit) const;

	static float GetStaticRange2D(const CWeapon* w, const WeaponDef* wd, float modHeightDiff, float modProjGravity);
	static float GetLiveRange2D(const CWeapon* w, const WeaponDef* wd, float modHeightDiff, float modProjGravity) { return (w->GetRange2D(0.0f, modHeightDiff)); }

	virtual float GetRange2D(float boost, float ydiff) const;
	virtual void UpdateProjectileSpeed(const float val) { projectileSpeed = val; }
	virtual void UpdateRange(const float val) { range = val; }

	bool AutoTarget();
	void AimReady(const int value);
	void Fire(const bool scriptCall);

	float ExperienceErrorScale() const;
	float MoveErrorExperience() const;
	float AccuracyExperience() const { return (accuracyError * ExperienceErrorScale()); }
	float SprayAngleExperience() const { return (sprayAngle * ExperienceErrorScale()); }
	float3 SalvoErrorExperience() const { return (salvoError * ExperienceErrorScale()); }

	bool StopAttackingTargetIf(const std::function<bool(const SWeaponTarget&)>& pred);
	bool StopAttackingAllyTeam(const int ally);

	bool IsFastAutoRetargetingEnabled() const { return fastAutoRetargeting; }
	void UpdateWeaponErrorVector();
	void UpdateWeaponVectors();
protected:
	virtual void FireImpl(const bool scriptCall) {}
	virtual void UpdateWantedDir();
	virtual float3 ComputeWantedDirMT(const float3& targetPos, bool& outCacheMiss) const;
	virtual void CommitWantedDirCache(const float3& targetVec, const float3& launchDir) {}
	virtual float GetPredictedImpactTime(const float3& p) const; //< how long time we predict it take for a projectile to reach target

	ProjectileParams GetProjectileParams();
	static bool TargetUnderWater(const float3& tgtPos, const SWeaponTarget&);
	static bool TargetInWater(const float3& tgtPos, const SWeaponTarget&);

	void UpdateWeaponPieces(const bool updateAimFrom = true);
	float3 GetLeadVec(const CUnit* unit) const;
	float GetAccuratePredictedImpactTime(const float3& targetPos, const float3& targetSpeed) const;
	float GetSafeInterceptTime(const float3& targetPos, const float3& targetSpeed) const;

	float GetShapedWeaponRange(const float3& dir, float maxLength) const;
private:
	WeaponVectorsState SaveWeaponVectors() const;
	void LoadWeaponVectors(const WeaponVectorsState& wvs);

	void UpdateAim();
	void UpdateFire();
	void UpdateFireAfterTryTarget();
	bool UpdateStockpile();
	void UpdateSalvo();

	void UpdateInterceptTarget();
	bool AllowWeaponAutoTarget() const;
	bool CobBlockShot() const;
	bool CheckAimingAngle() const;
	bool CheckAimingAngleForPos(const float3& targetPos) const;
	bool CanCallAimingScript(bool validAngle) const;
	bool CanCallAimingScriptForDir(const float3& dir, bool validAngle) const;
	bool CanFireWithState(bool curAngleGood, const float3& curWantedDir, const float3& curLastRequestedDir) const;
	bool CallAimingScript(bool waitForAim);
	void HoldIfTargetInvalid();
	void SlowUpdateCommon();
	bool AutoTargetAllowed();

	bool TryTarget(const float3& tgtPos, const SWeaponTarget& trg, bool preFire = false) const;
public:
	CUnit* owner;
	CWeapon* slavedTo;                      // use this weapon to choose target

	const WeaponDef* weaponDef;

	const DynDamageArray* damages;

	int weaponNum;                          // ordering among owner's weapons

	int aimFromPiece;
	int muzzlePiece;

	int reaimTime;                          // time between successive reaims in ticks

	int reloadTime;                         // time between successive fires in ticks
	int reloadStatus;                       // next tick the weapon can fire again

	int salvoDelay;                         // delay between shots in a salvo
	int salvoSize;                          // number of shots in a salvo
	int projectilesPerShot;                 // number of projectiles per shot
	int nextSalvo;                          // when the next shot in the current salvo will fire
	int salvoLeft;                          // number of shots left in current salvo
	int salvoWindup;                        // delay before first shot (in frames)
	int ttl;                                // flight time for most projectile type weapons except for Starburst

	float range;
	float projectileSpeed;
	float accuracyError;                    // inaccuracy of whole salvo
	float sprayAngle;                       // inaccuracy of individual shots inside salvo
	float predictSpeedMod;                  // how the weapon predicts the speed of the units goes -> 1 when experience increases

	bool hasBlockShot;                      // set when the script has a BlockShot() function for this weapon
	bool hasTargetWeight;                   // set when there's a TargetWeight() function for this weapon
	bool angleGood;                         // set when script indicated ready to fire
	bool avoidTarget;                       // set when the script wants the weapon to pick a new target, reset once one has been chosen
	bool onlyForward;                       // can only fire in the forward direction of the unit (for aircraft mostly?)
	bool doTargetGroundPos;                 // (used for bombers) target the ground pos under the unit instead of the center aimPos
	bool noAutoTarget;
	bool alreadyWarnedAboutMissingPieces;

	unsigned int badTargetCategory;         // targets in this category get a lot lower targeting priority
	unsigned int onlyTargetCategory;        // only targets in this category can be targeted (default 0xffffffff)

	float buildPercent;                     // how far we have come on building current missile if stockpiling
	int numStockpiled;                      // how many missiles we have stockpiled
	int numStockpileQued;                   // how many weapons the user have added to our que

	int lastAimedFrame;                     // when the last AimWeapon script callin was performed
	int lastTargetRetry;                    // when we last recalculated target selection

	float maxForwardAngleDif;               // for onlyForward/!turret weapons, max. angle between owner->frontdir and (targetPos - owner->pos) (derived from UnitDefWeapon::maxAngleDif)
	float maxMainDirAngleDif;               // for !onlyForward/turret weapons, max. angle from <mainDir> the weapon can aim (derived from WeaponDef::tolerance)

	float heightBoostFactor;                // controls cannon range height boost. default: -1 -- automatically calculate a more or less sane value
	float autoTargetRangeBoost;

	unsigned int avoidFlags;
	unsigned int collisionFlags;

	float3 relAimFromPos;                   // aimFromPos relative to the unit
	float3 aimFromPos;                      // absolute weapon pos
	float3 relWeaponMuzzlePos;              // position of the firepoint
	float3 weaponMuzzlePos;
	float3 weaponDir;
	float3 mainDir;                         // main aiming-direction of weapon
	float3 wantedDir;                       // norm(currentTargetPos - weaponMuzzlePos)
	float3 lastRequestedDir;                // last angle we called the script with

	float3 salvoError;                      // error vector for the whole salvo
	float3 errorVector;
	float3 errorVectorAdd;

	float muzzleFlareSize;                  // size of muzzle flare if drawn

	float weaponAimAdjustPriority;
	bool fastAutoRetargeting;
	bool fastQueryPointUpdate;
	unsigned int accurateLeading;
	unsigned int burstControlWhenOutOfArc;

protected:
	SWeaponTarget currentTarget;
	float3 currentTargetPos;

	// projectiles that are on the way to our interception zone
	// (eg. nuke toward a repulsor, or missile toward a shield)
	std::vector<int> incomingProjectileIDs;
};

#endif /* WEAPON_H */
