
IF(BUILD_BULLET3)
	SUBDIRS(  Bullet3OpenCL Bullet3Serialize/Bullet2FileLoader Bullet3Dynamics Bullet3Collision Bullet3Geometry )
ENDIF(BUILD_BULLET3)


SUBDIRS(   BulletInverseDynamics BulletSoftBody BulletCollision BulletDynamics LinearMath Bullet3Common)


IF(INSTALL_LIBS)
	#INSTALL of other files requires CMake 2.6
	IF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)
		IF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
			# Don't actually need to install any common files, the frameworks include everything
		ELSE (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
			INSTALL(FILES btBulletCollisionCommon.h btBulletDynamicsCommon.h  DESTINATION ${INCLUDE_INSTALL_DIR})
		ENDIF (APPLE AND BUILD_SHARED_LIBS AND FRAMEWORK)
	ENDIF (${CMAKE_MAJOR_VERSION}.${CMAKE_MINOR_VERSION} GREATER 2.5)
ENDIF(INSTALL_LIBS)

# MSVC keeps the debug information of a static library in a compiler PDB, which Visual Studio writes next to the
# library as $(OutDir)$(TargetName).pdb. Install it with the library: the objects in the library refer to it, and
# linking the installed libraries away from this build folder otherwise gives LNK4099. OPTIONAL because there is no
# PDB when the libraries are built without /Zi. The libraries are listed here (as in SUBDIRS above) because SUBDIRS
# defines their targets only after this file; generator expressions are resolved later. TARGET_FILE_BASE_NAME
# (which includes the configuration postfix, e.g. LinearMath_debug) needs CMake 3.15.
IF (INSTALL_LIBS AND MSVC AND NOT BUILD_SHARED_LIBS AND NOT INTERNAL_CREATE_DISTRIBUTABLE_MSVC_PROJECTFILES AND NOT CMAKE_VERSION VERSION_LESS 3.15)
	SET(BULLET_PDB_LIBRARIES BulletInverseDynamics BulletSoftBody BulletCollision BulletDynamics LinearMath Bullet3Common)
	IF(BUILD_BULLET3)
		LIST(APPEND BULLET_PDB_LIBRARIES Bullet3OpenCL_clew Bullet2FileLoader Bullet3Dynamics Bullet3Collision Bullet3Geometry)
	ENDIF(BUILD_BULLET3)
	FOREACH(lib ${BULLET_PDB_LIBRARIES})
		INSTALL(FILES "$<TARGET_FILE_DIR:${lib}>/$<TARGET_FILE_BASE_NAME:${lib}>.pdb" DESTINATION lib${LIB_SUFFIX} OPTIONAL)
	ENDFOREACH(lib)
ENDIF ()
